"""Structure-aware chunking: paragraphs -> sentences -> (clauses -> words) only when unavoidable.

Chunks never span pages, so every chunk maps to exactly one page number for citations.
Overlap is built from *whole* trailing sentences so no chunk starts mid-sentence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from config import settings
from loaders import LoadedDocument

# Sentence terminators for English and Arabic (؟ is the Arabic question mark), followed by space.
_SENTENCE_END = re.compile(r"(?<=[.!?؟…])\s+|(?<=[.!?؟…][\"'”»)])\s+")
# Clause separators, used only to break sentences that are longer than a whole chunk.
_CLAUSE_END = re.compile(r"(?<=[,;:،؛])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    file_name: str
    file_hash: str
    page_number: int
    chunk_index: int  # position within the document, 0-based

    @property
    def chunk_id(self) -> str:
        return f"{self.file_hash[:16]}-{self.chunk_index:05d}"


def split_sentences(text: str) -> list[str]:
    """Split one paragraph into sentences. Line wraps inside a paragraph are treated as spaces."""
    text = re.sub(r"\s*\n\s*", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _split_oversized(sentence: str, limit: int) -> list[str]:
    """Break a sentence longer than `limit` at clause boundaries, then at word boundaries."""
    if len(sentence) <= limit:
        return [sentence]
    pieces: list[str] = []
    for clause in _CLAUSE_END.split(sentence):
        if len(clause) <= limit:
            pieces.append(clause)
            continue
        current = ""
        for word in clause.split():
            candidate = f"{current} {word}".strip()
            if len(candidate) > limit and current:
                pieces.append(current)
                current = word
            else:
                current = candidate
        if current:
            pieces.append(current)
    # Re-pack small clauses together so we don't emit lots of tiny units.
    return _pack(pieces, limit, overlap=0)


def _pack(units: list[str], limit: int, overlap: int, joiners: list[str] | None = None) -> list[str]:
    """Greedily pack text units into chunks <= limit, carrying whole trailing units as overlap.

    `joiners[i]` is the separator placed *before* units[i] (paragraph break vs. space).
    """
    joiners = joiners or [" "] * len(units)
    chunks: list[str] = []
    current: list[int] = []  # indices into units
    length = 0

    def text_of(idx: list[int]) -> str:
        return "".join((joiners[i] if n else "") + units[i] for n, i in enumerate(idx)).strip()

    for i, unit in enumerate(units):
        added = len(unit) + (len(joiners[i]) if current else 0)
        if current and length + added > limit:
            chunks.append(text_of(current))
            # Overlap: keep trailing whole units whose combined length fits in `overlap`.
            carry: list[int] = []
            carried = 0
            for j in reversed(current):
                if carried + len(units[j]) > overlap:
                    break
                carry.insert(0, j)
                carried += len(units[j]) + 1
            # Never carry so much that the new unit cannot fit.
            while carry and carried + len(unit) > limit:
                carried -= len(units[carry.pop(0)]) + 1
            current, length = carry, max(carried - 1, 0)
            added = len(unit) + (len(joiners[i]) if current else 0)
        current.append(i)
        length += added
    if current:
        chunks.append(text_of(current))
    return chunks


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """Chunk a single page/section of text."""
    chunk_size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    units: list[str] = []
    joiners: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        first_in_paragraph = True
        for sentence in split_sentences(paragraph):
            for piece in _split_oversized(sentence, chunk_size):
                units.append(piece)
                joiners.append("\n\n" if first_in_paragraph and units[:-1] else " ")
                first_in_paragraph = False
    return _pack(units, chunk_size, overlap, joiners) if units else []


def chunk_document(doc: LoadedDocument, chunk_size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in doc.pages:
        for piece in chunk_text(page.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    text=piece,
                    file_name=doc.file_name,
                    file_hash=doc.file_hash,
                    page_number=page.page_number,
                    chunk_index=len(chunks),
                )
            )
    return chunks
