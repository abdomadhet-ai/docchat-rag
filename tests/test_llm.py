"""Pipeline logic in llm.py with a scripted fake LLM and a stubbed retriever (no API calls)."""

from __future__ import annotations

from dataclasses import replace

import pytest

import llm
from chunking import Chunk
from config import settings
from llm import NOT_FOUND_MESSAGES, NOT_FOUND_TOKEN, ask, condense_question, detect_language, summarize_document
from retrieval import RetrievalResult
from vectorstore import RetrievedChunk


class FakeLLM:
    name = "fake/model"

    def __init__(self, replies: list[str] | None = None, default: str = "ok") -> None:
        self.replies = list(replies or [])
        self.default = default
        self.calls: list[tuple[str, list[dict]]] = []

    def complete(self, system: str, messages: list[dict], max_tokens: int, effort: str = "medium") -> str:
        self.calls.append((system, messages))
        return self.replies.pop(0) if self.replies else self.default


def _chunk(text: str, page: int = 1, name: str = "doc.pdf", idx: int = 0) -> Chunk:
    return Chunk(text=text, file_name=name, file_hash="h" * 64, page_number=page, chunk_index=idx)


def _result(scores: list[float]) -> RetrievalResult:
    chunks = [RetrievedChunk(_chunk(f"passage {i}", page=i + 1, idx=i), 0.8, s) for i, s in enumerate(scores)]
    return RetrievalResult(query="q", chunks=chunks, candidates=len(chunks))


@pytest.fixture
def stub_retrieve(monkeypatch: pytest.MonkeyPatch):
    def install(result: RetrievalResult) -> list[str]:
        queries: list[str] = []

        def fake_retrieve(store, query, file_hashes=None, **_kw):  # type: ignore[no-untyped-def]
            queries.append(query)
            return result

        monkeypatch.setattr(llm, "retrieve", fake_retrieve)
        return queries

    return install


# ------------------------------------------------------------------------ language & condensing


@pytest.mark.parametrize(
    ("text", "expected"),
    [("What is the price?", "en"), ("ما هو السعر؟", "ar"), ("الباقة بكام؟ Business plan", "ar"), ("", "en")],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_english_question_without_history_skips_llm() -> None:
    fake = FakeLLM()
    assert condense_question(fake, [], "What is the price?") == "What is the price?"
    assert fake.calls == []


def test_arabic_question_is_rewritten_even_without_history() -> None:
    fake = FakeLLM(["ما هي مدة استرجاع الملف المحذوف؟"])
    assert condense_question(fake, [], "هقدر أرجّع الملف لحد إمتى؟") == "ما هي مدة استرجاع الملف المحذوف؟"
    assert len(fake.calls) == 1


def test_follow_up_uses_history() -> None:
    fake = FakeLLM(["Is there an annual discount on the Sahab business plan?"])
    history = [{"role": "user", "content": "How much is the Sahab business plan?"}, {"role": "assistant", "content": "120 EGP."}]
    out = condense_question(fake, history, "Any discount if I pay yearly?")
    assert out == "Is there an annual discount on the Sahab business plan?"
    assert "Sahab business plan" in fake.calls[0][1][0]["content"]


# ------------------------------------------------------------------------ ask()


def test_low_relevance_refuses_without_calling_llm(stub_retrieve) -> None:
    stub_retrieve(_result([settings.min_relevance / 10]))
    fake = FakeLLM()
    answer = ask(fake, store=None, question="What is the CEO's name?")  # type: ignore[arg-type]
    assert not answer.found
    assert answer.text == NOT_FOUND_MESSAGES["en"]
    assert fake.calls == []


def test_not_found_sentinel_is_localised(stub_retrieve) -> None:
    stub_retrieve(_result([0.9]))
    fake = FakeLLM(["ما هي سياسة الإجازات؟", NOT_FOUND_TOKEN])  # condense, then answer
    answer = ask(fake, store=None, question="إيه سياسة الإجازات؟")  # type: ignore[arg-type]
    assert not answer.found
    assert answer.text == NOT_FOUND_MESSAGES["ar"]


def test_answer_citations_map_to_chunks(stub_retrieve) -> None:
    stub_retrieve(_result([0.9, 0.8, 0.7]))
    fake = FakeLLM(["The allowance is 70 USD [2]. Approval is needed [3][2]. Bogus ref [9]."])
    answer = ask(fake, store=None, question="What is the allowance?")  # type: ignore[arg-type]
    assert answer.found
    assert [c.number for c in answer.citations] == [2, 3]  # deduplicated, sorted, out-of-range ignored
    assert answer.citations[0].page_number == 2
    assert answer.citations[0].snippet == "passage 1"


def test_retrieval_uses_rewritten_query_and_prompt_keeps_original(stub_retrieve) -> None:
    queries = stub_retrieve(_result([0.9]))
    fake = FakeLLM(["ما مدة الاسترجاع؟", "ثلاثون يومًا [1]."])
    ask(fake, store=None, question="أرجّعه لحد إمتى؟")  # type: ignore[arg-type]
    assert queries == ["ما مدة الاسترجاع؟"]
    answer_prompt = fake.calls[1][1][-1]["content"]
    assert "Question: أرجّعه لحد إمتى؟" in answer_prompt
    assert '<excerpt id="1" file="doc.pdf" page="1">' in answer_prompt


# ------------------------------------------------------------------------ summarisation


def test_short_document_single_pass() -> None:
    fake = FakeLLM(["**Overview**\n- point"])
    out = summarize_document(fake, [_chunk("Short English text.")])
    assert out.startswith("**Overview**")
    assert len(fake.calls) == 1
    assert "English" in fake.calls[0][0]


def test_long_document_uses_map_reduce(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "settings", replace(settings, single_pass_char_limit=1_000, map_batch_chars=500))
    chunks = [_chunk("نص عربي طويل عن تقرير الشركة. " * 12, page=i + 1, idx=i) for i in range(8)]
    fake = FakeLLM(default="- نقطة")
    progress: list[str] = []
    summarize_document(fake, chunks, on_progress=progress.append)
    systems = [system for system, _ in fake.calls]
    map_calls = [s for s in systems if "one section of a longer document" in s]
    reduce_calls = [s for s in systems if "consecutive sections" in s]
    assert len(map_calls) == 8 and len(reduce_calls) >= 1
    assert "Arabic" in map_calls[0]
    assert any("map step" in p for p in progress)


def test_empty_document_raises() -> None:
    with pytest.raises(llm.LLMError):
        summarize_document(FakeLLM(), [])


# ------------------------------------------------------------------------ conversation requests


def test_conversation_request_skips_retrieval(stub_retrieve) -> None:
    queries = stub_retrieve(_result([0.9]))
    history = [{"role": "assistant", "content": "**Summary: notes.docx**\n\n- Normalization reduces duplication."}]
    fake = FakeLLM([llm.CHAT_TOKEN, "**ملخص**\n- التطبيع يقلل التكرار."])
    answer = ask(fake, store=None, question="قول التلخيص بالعربي", history=history)  # type: ignore[arg-type]
    assert answer.found and "التطبيع" in answer.text
    assert queries == []  # no document search for "translate the summary"
    system, messages = fake.calls[1]
    assert system == llm.CHAT_SYSTEM_PROMPT
    assert messages[0]["content"].startswith("**Summary")


def test_chat_token_without_history_falls_back_to_search(stub_retrieve) -> None:
    queries = stub_retrieve(_result([0.9]))
    fake = FakeLLM([llm.CHAT_TOKEN, "answer [1]"])
    ask(fake, store=None, question="ترجم الكلام ده", history=[])  # type: ignore[arg-type]
    assert queries == ["ترجم الكلام ده"]
