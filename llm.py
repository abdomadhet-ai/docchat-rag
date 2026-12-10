"""LLM layer: provider clients, prompts, grounded Q&A with citations, and map-reduce summarisation."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal, Protocol

from chunking import Chunk
from config import settings
from retrieval import RetrievalResult, retrieve
from vectorstore import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": "user" | "assistant", "content": str}
Effort = Literal["low", "medium", "high"]

NOT_FOUND_TOKEN = "<<NOT_FOUND>>"
# Emitted by the query-rewriting step when the message is about the conversation itself
# ("translate the summary", "make it shorter") rather than a new question about the documents.
CHAT_TOKEN = "<<CHAT>>"
NOT_FOUND_MESSAGES = {
    "ar": "لم أجد إجابة لهذا السؤال في الملفات المرفوعة.",
    "en": "I couldn't find the answer to this question in the uploaded files.",
}


class LLMError(Exception):
    """Raised with a message that is safe to show directly to the end user."""


# =============================================================================== language


_ARABIC_CHAR = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")
_LATIN_CHAR = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> Literal["ar", "en"]:
    """Cheap script-based detection; good enough to pick the reply language and fallback messages.

    Arabic speakers often mix in English product names or terms ("الباقة بكام؟ Business plan"), so a
    text counts as Arabic once Arabic letters are at least 30% of all letters, not a majority.
    """
    arabic = len(_ARABIC_CHAR.findall(text))
    latin = len(_LATIN_CHAR.findall(text))
    if arabic == 0:
        return "en"
    return "ar" if arabic / (arabic + latin) >= 0.3 else "en"


# =============================================================================== providers


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, messages: list[Message], max_tokens: int, effort: Effort = "medium") -> str: ...


class AnthropicClient:
    def __init__(self, model: str) -> None:
        import anthropic

        if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            raise LLMError("ANTHROPIC_API_KEY is not set. Add it to your .env file. · مفتاح Claude مش موجود في ملف .env.")
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(max_retries=3)
        self.model = model
        self.name = f"anthropic/{model}"

    def complete(self, system: str, messages: list[Message], max_tokens: int, effort: Effort = "medium") -> str:
        a = self._anthropic
        try:
            # Server-side refusal fallback: if the model declines on a safety false-positive,
            # the API transparently retries on a fallback model instead of returning nothing.
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,  # type: ignore[arg-type]
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.AuthenticationError as exc:
            raise LLMError("Invalid Anthropic API key. · مفتاح Claude غلط.") from exc
        except a.PermissionDeniedError as exc:
            raise LLMError("The API key does not have access to this model. · المفتاح مش مسموح له بالموديل ده.") from exc
        except a.NotFoundError as exc:
            raise LLMError(f"Model '{self.model}' was not found. · الموديل مش موجود.") from exc
        except a.RateLimitError as exc:
            raise LLMError("Rate limit reached — please wait a moment and try again. · وصلت للحد المسموح، استنى شوية.") from exc
        except a.BadRequestError as exc:
            raise LLMError(f"The request was rejected by the API: {exc.message}") from exc
        except a.APIStatusError as exc:
            raise LLMError(f"Claude API error ({exc.status_code}). Please try again later. · خدمة Claude فيها مشكلة.") from exc
        except a.APIConnectionError as exc:
            raise LLMError("Could not reach the Claude API — check your internet connection. · مش قادر أوصل لـ Claude.") from exc

        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request. · الموديل رفض يجاوب على الطلب ده.")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if response.stop_reason == "max_tokens":
            logger.warning("Response truncated at max_tokens=%s", max_tokens)
        return text


class OpenAIClient:
    def __init__(self, model: str) -> None:
        import openai

        if not os.getenv("OPENAI_API_KEY"):
            raise LLMError("OPENAI_API_KEY is not set. Add it to your .env file. · مفتاح OpenAI مش موجود في ملف .env.")
        self._openai = openai
        self._client = openai.OpenAI(max_retries=3)
        self.model = model
        self.name = f"openai/{model}"

    def complete(self, system: str, messages: list[Message], max_tokens: int, effort: Effort = "medium") -> str:
        o = self._openai
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *messages],  # type: ignore[list-item]
                max_completion_tokens=max_tokens,
            )
        except o.AuthenticationError as exc:
            raise LLMError("Invalid OpenAI API key. · مفتاح OpenAI غلط.") from exc
        except o.PermissionDeniedError as exc:
            raise LLMError("The API key does not have access to this model. · المفتاح مش مسموح له بالموديل ده.") from exc
        except o.NotFoundError as exc:
            raise LLMError(f"Model '{self.model}' was not found. · الموديل مش موجود.") from exc
        except o.RateLimitError as exc:
            raise LLMError("Rate limit or quota reached — try again later. · وصلت للحد المسموح أو الرصيد خلص.") from exc
        except o.BadRequestError as exc:
            raise LLMError(f"The request was rejected by the API: {exc.message}") from exc
        except o.APIStatusError as exc:
            raise LLMError(f"OpenAI API error ({exc.status_code}). Please try again later.") from exc
        except o.APIConnectionError as exc:
            raise LLMError("Could not reach the OpenAI API — check your internet connection.") from exc
        return (response.choices[0].message.content or "").strip()


def get_llm(provider: str | None = None) -> LLMClient:
    provider = (provider or settings.llm_provider).lower()
    if provider == "anthropic":
        return AnthropicClient(settings.anthropic_model)
    if provider == "openai":
        return OpenAIClient(settings.openai_model)
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use 'anthropic' or 'openai'.")


# =============================================================================== prompts

QA_SYSTEM_PROMPT = f"""You are a document question-answering assistant. You answer strictly from the numbered \
excerpts the user provides from their uploaded files — never from your own knowledge.

Rules:
1. Use only facts stated in the excerpts. Do not add outside knowledge, assumptions, or guesses.
2. Cite every factual statement with the excerpt number in square brackets, e.g. [1] or [2][4]. \
Only cite excerpts that actually support the statement.
3. If the excerpts do not contain the answer, reply with exactly {NOT_FOUND_TOKEN} and nothing else. \
If they answer only part of the question, answer that part and say clearly what is not covered in the files.
4. Reply in the same language as the user's question. If the question is in Arabic — Modern Standard or a \
dialect such as Egyptian — reply in Arabic, mirroring the user's register while staying clear. If it is in \
English, reply in English, even if the excerpts are in another language.
5. Be concise and direct. Use short bullet points only when listing several items."""

CONDENSE_SYSTEM_PROMPT = f"""You turn the user's latest message into a search query for a document retrieval system.

- Make it a single standalone question that can be understood without the conversation, resolving pronouns \
and references (e.g. "it", "that clause", "ده", "الكلام ده") using the conversation history, if any.
- If the message is in an Arabic dialect (e.g. Egyptian), rewrite it in Modern Standard Arabic; the \
documents are written in formal language and dialect words hurt retrieval. Keep English as English.
- Do not answer the question and do not add information that is not in the message or the history.
- Exception: if the latest message is not a new question about the documents but a request to act on the \
conversation itself — e.g. translate, shorten, reformat, simplify or explain a previous assistant reply or \
summary ("قول التلخيص بالعربي", "make that shorter", "translate your last answer") — output exactly {CHAT_TOKEN}.

Output only the rewritten question (or {CHAT_TOKEN}) — no preamble, no quotes."""

CHAT_SYSTEM_PROMPT = """You are a document assistant. The user is asking you to transform something already in \
this conversation — for example translate, shorten, simplify, reformat or explain a previous reply or document \
summary. Work only from the conversation content: do not add facts that are not already there. Keep citation \
markers like [1] where they still apply. Reply in the language the user asks for; if none is specified, reply \
in the language of the user's latest message."""

SUMMARY_SYSTEM_PROMPT = """You summarise documents faithfully. Use only information in the provided text — \
never add facts. Write in {language}. Output Markdown bullet points: start with a one-line overview in bold, \
then 5–10 key points covering the main ideas, important numbers, dates, decisions and conclusions."""

MAP_SYSTEM_PROMPT = """You are summarising one section of a longer document. Extract the key points of this \
section as concise Markdown bullet points (at most 8), keeping important numbers, names, dates and conclusions. \
Use only the provided text. Write in {language}."""

REDUCE_SYSTEM_PROMPT = """You are given bullet-point summaries of consecutive sections of one document. Merge \
them into one coherent summary of the whole document: remove duplicates, keep the most important points, and \
preserve key numbers and conclusions. Use only the information given. Write in {language}. Output Markdown: \
a one-line overview in bold, then 5–10 key bullet points."""

_LANGUAGE_NAMES = {"ar": "Arabic (Modern Standard Arabic)", "en": "English"}


# =============================================================================== Q&A


@dataclass
class Citation:
    number: int
    file_name: str
    page_number: int
    snippet: str
    score: float


@dataclass
class Answer:
    text: str
    found: bool
    citations: list[Citation] = field(default_factory=list)
    standalone_question: str = ""
    retrieval: RetrievalResult | None = None


def _format_excerpts(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f'<excerpt id="{i}" file="{c.chunk.file_name}" page="{c.chunk.page_number}">\n{c.chunk.text}\n</excerpt>'
        for i, c in enumerate(chunks, start=1)
    )


def condense_question(llm: LLMClient, history: list[Message], question: str) -> str:
    """Build the retrieval query: resolve follow-ups ("what about its price?") and normalise Arabic
    dialect to MSA. English questions with no history skip the extra LLM call."""
    recent = history[-settings.history_turns :]
    if not recent and detect_language(question) == "en":
        return question
    transcript = "\n".join(f"{m['role'].upper()}: {m['content'][:1500]}" for m in recent) or "(no previous messages)"
    prompt = f"<conversation>\n{transcript}\n</conversation>\n\nLatest message: {question}"
    rewritten = llm.complete(CONDENSE_SYSTEM_PROMPT, [{"role": "user", "content": prompt}], max_tokens=300, effort="low")
    return rewritten.strip().strip('"') or question


_CITATION_REF = re.compile(r"\[(\d+)\]")


def _extract_citations(text: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    cited = sorted({int(n) for n in _CITATION_REF.findall(text) if 1 <= int(n) <= len(chunks)})
    return [
        Citation(
            number=n,
            file_name=chunks[n - 1].chunk.file_name,
            page_number=chunks[n - 1].chunk.page_number,
            snippet=chunks[n - 1].chunk.text,
            score=chunks[n - 1].rerank_score or 0.0,
        )
        for n in cited
    ]


def ask(
    llm: LLMClient,
    store: VectorStore,
    question: str,
    history: list[Message] | None = None,
    file_hashes: list[str] | None = None,
) -> Answer:
    """Full RAG turn: condense follow-up -> retrieve + rerank -> grounded answer with citations."""
    history = history or []
    language = detect_language(question)
    standalone = condense_question(llm, history, question)

    if CHAT_TOKEN in standalone and history:
        # A request about the conversation itself (translate / shorten a previous reply): no retrieval.
        messages = [*history[-settings.history_turns :], {"role": "user", "content": question}]
        text = llm.complete(CHAT_SYSTEM_PROMPT, messages, max_tokens=settings.max_output_tokens, effort="low")
        return Answer(text=text, found=True, standalone_question="")
    if CHAT_TOKEN in standalone:  # no history to act on: treat it as a normal question
        standalone = question

    result = retrieve(store, standalone, file_hashes=file_hashes)

    if not result.answerable:
        # Nothing relevant enough was retrieved: refuse without spending an LLM call (and without risk).
        return Answer(NOT_FOUND_MESSAGES[language], found=False, standalone_question=standalone, retrieval=result)

    user_content = (
        f"<excerpts>\n{_format_excerpts(result.chunks)}\n</excerpts>\n\n"
        f"Question: {question}"
        + (f"\n(Standalone form of the question, for reference: {standalone})" if standalone != question else "")
    )
    # Recent turns go in as real messages so the answer stays coherent with the conversation.
    messages = [*history[-settings.history_turns :], {"role": "user", "content": user_content}]
    text = llm.complete(QA_SYSTEM_PROMPT, messages, max_tokens=settings.max_output_tokens, effort="medium")

    if not text or NOT_FOUND_TOKEN in text:
        return Answer(NOT_FOUND_MESSAGES[language], found=False, standalone_question=standalone, retrieval=result)
    return Answer(
        text=text,
        found=True,
        citations=_extract_citations(text, result.chunks),
        standalone_question=standalone,
        retrieval=result,
    )


# =============================================================================== summarisation


def _group_chunks(chunks: list[Chunk], max_chars: int) -> list[str]:
    groups: list[str] = []
    current: list[str] = []
    size = 0
    for c in chunks:
        if current and size + len(c.text) > max_chars:
            groups.append("\n\n".join(current))
            current, size = [], 0
        current.append(f"[page {c.page_number}] {c.text}")
        size += len(c.text)
    if current:
        groups.append("\n\n".join(current))
    return groups


def summarize_document(
    llm: LLMClient,
    chunks: list[Chunk],
    language: Literal["ar", "en"] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> str:
    """Single-pass summary for short documents; map-reduce for long ones."""
    if not chunks:
        raise LLMError("This document has no indexed text to summarise. · الملف مفيهوش نص يتلخص.")
    notify = on_progress or (lambda _msg: None)
    full_text = "\n\n".join(c.text for c in chunks)
    language = language or detect_language(full_text[:5000])
    lang_name = _LANGUAGE_NAMES[language]

    if len(full_text) <= settings.single_pass_char_limit:
        notify("Summarising in a single pass…")
        return llm.complete(
            SUMMARY_SYSTEM_PROMPT.format(language=lang_name),
            [{"role": "user", "content": f"<document>\n{full_text}\n</document>"}],
            max_tokens=2000,
            effort="medium",
        )

    # --- Map: summarise each section independently (in parallel). ---
    groups = _group_chunks(chunks, settings.map_batch_chars)
    notify(f"Long document: summarising {len(groups)} sections (map step)…")
    map_system = MAP_SYSTEM_PROMPT.format(language=lang_name)

    def summarise_group(text: str) -> str:
        return llm.complete(map_system, [{"role": "user", "content": f"<section>\n{text}\n</section>"}], 1200, "low")

    with ThreadPoolExecutor(max_workers=4) as pool:
        partials = list(pool.map(summarise_group, groups))

    # --- Reduce: merge partial summaries; recurse if they are still too long for one call. ---
    reduce_system = REDUCE_SYSTEM_PROMPT.format(language=lang_name)
    round_no = 1
    while True:
        notify(f"Combining section summaries (reduce step {round_no})…")
        joined = "\n\n".join(f"<section_summary index=\"{i}\">\n{p}\n</section_summary>" for i, p in enumerate(partials, 1))
        if len(joined) <= settings.single_pass_char_limit or len(partials) <= 2:
            return llm.complete(reduce_system, [{"role": "user", "content": joined}], max_tokens=2000, effort="medium")
        # Merge in pairs of ~4 and loop.
        batches = [partials[i : i + 4] for i in range(0, len(partials), 4)]
        partials = [
            llm.complete(reduce_system, [{"role": "user", "content": "\n\n".join(b)}], max_tokens=1500, effort="low")
            for b in batches
        ]
        round_no += 1
