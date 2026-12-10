from __future__ import annotations

import re

import pytest

from chunking import chunk_document, chunk_text, split_sentences
from loaders import LoadedDocument, Page

EN_SENTENCES = [f"This is English sentence number {i} and it talks about topic {i % 7}." for i in range(60)]
AR_SENTENCES = [f"هذه هي الجملة العربية رقم {i} وهي تتحدث عن الموضوع {i % 5}." for i in range(60)]

SENTENCE_END = re.compile(r"[.!?؟…]$")


def _all_sentences(chunks: list[str]) -> set[str]:
    return {s for c in chunks for s in split_sentences(c)}


def test_split_sentences_english_and_arabic() -> None:
    assert split_sentences("Hi there. How are you? Fine!") == ["Hi there.", "How are you?", "Fine!"]
    assert split_sentences("كيف حالك؟ أنا بخير. شكرا!") == ["كيف حالك؟", "أنا بخير.", "شكرا!"]


def test_split_sentences_does_not_break_decimals() -> None:
    assert split_sentences("The rate is 3.5 percent. Done.") == ["The rate is 3.5 percent.", "Done."]


@pytest.mark.parametrize("sentences", [EN_SENTENCES, AR_SENTENCES])
def test_chunks_respect_size_limit(sentences: list[str]) -> None:
    chunks = chunk_text(" ".join(sentences), chunk_size=800, overlap=150)
    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)


@pytest.mark.parametrize("sentences", [EN_SENTENCES, AR_SENTENCES])
def test_chunks_never_cut_mid_sentence(sentences: list[str]) -> None:
    chunks = chunk_text(" ".join(sentences), chunk_size=800, overlap=150)
    for chunk in chunks:
        assert SENTENCE_END.search(chunk), f"chunk ends mid-sentence: ...{chunk[-40:]}"
        # Every sentence inside a chunk must be one of the original, complete sentences.
        assert set(split_sentences(chunk)) <= set(sentences)


@pytest.mark.parametrize("sentences", [EN_SENTENCES, AR_SENTENCES])
def test_no_content_is_lost(sentences: list[str]) -> None:
    chunks = chunk_text(" ".join(sentences), chunk_size=800, overlap=150)
    assert _all_sentences(chunks) == set(sentences)


def test_consecutive_chunks_overlap_with_whole_sentences() -> None:
    chunks = chunk_text(" ".join(EN_SENTENCES), chunk_size=800, overlap=150)
    for prev, nxt in zip(chunks, chunks[1:]):
        first_sentence_of_next = split_sentences(nxt)[0]
        assert first_sentence_of_next in split_sentences(prev), "expected the next chunk to start with carried-over text"
        overlap = len(first_sentence_of_next)
        assert overlap <= 150


def test_zero_overlap_produces_disjoint_chunks() -> None:
    chunks = chunk_text(" ".join(EN_SENTENCES), chunk_size=800, overlap=0)
    total = sum(len(split_sentences(c)) for c in chunks)
    assert total == len(EN_SENTENCES)


def test_paragraph_breaks_are_preserved_inside_chunks() -> None:
    text = "First paragraph sentence one. Sentence two.\n\nSecond paragraph here."
    [chunk] = chunk_text(text, chunk_size=800, overlap=150)
    assert chunk == "First paragraph sentence one. Sentence two.\n\nSecond paragraph here."


def test_line_wraps_inside_paragraph_become_spaces() -> None:
    [chunk] = chunk_text("This sentence was\nwrapped by the PDF\nrenderer.", chunk_size=800, overlap=0)
    assert chunk == "This sentence was wrapped by the PDF renderer."


def test_oversized_sentence_is_split_at_clauses_then_words() -> None:
    long_sentence = "، ".join(f"بند رقم {i} من القائمة الطويلة" for i in range(80)) + "."
    chunks = chunk_text(long_sentence, chunk_size=300, overlap=0)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    # No word was cut in half.
    assert set(" ".join(chunks).split()) <= set(long_sentence.split()) | {w.rstrip("،") for w in long_sentence.split()}


def test_sentence_without_any_punctuation_is_split_on_words() -> None:
    words = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(words, chunk_size=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks)
    assert " ".join(chunks).split() == words.split()


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("Hello.", chunk_size=100, overlap=100)


def test_chunk_document_metadata() -> None:
    doc = LoadedDocument(
        file_name="policy.pdf",
        file_hash="a" * 64,
        pages=[Page(" ".join(EN_SENTENCES[:20]), 1), Page(" ".join(AR_SENTENCES[:20]), 4)],
    )
    chunks = chunk_document(doc, chunk_size=800, overlap=150)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert {c.file_name for c in chunks} == {"policy.pdf"}
    assert {c.page_number for c in chunks} == {1, 4}
    # Chunks never span pages: Arabic text only appears on page 4.
    assert all(("الجملة" in c.text) == (c.page_number == 4) for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
