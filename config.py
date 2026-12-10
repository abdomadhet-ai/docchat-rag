"""Central configuration. Every tunable lives here and can be overridden via env vars / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
# Avoid the tokenizers fork-after-parallelism warning (Streamlit and thread pools fork/spawn).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_DIR = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    # --- LLM ---
    # "anthropic" (default, Claude) or "openai". Both are first-class implementations in llm.py.
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "anthropic").lower())
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4.1-mini"))
    max_output_tokens: int = 4096

    # --- Embeddings & reranking ---
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    # Dynamic int8 quantisation of the reranker's linear layers when running on CPU: ~2x faster
    # with near-identical ranking. Ignored on GPU.
    reranker_int8: bool = field(default_factory=lambda: _env("RERANKER_INT8", "true").lower() == "true")
    reranker_max_length: int = 384  # question + one ~800-char chunk fits comfortably
    # e5 was trained with these prefixes; omitting them noticeably hurts retrieval quality.
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "

    # --- Chunking ---
    chunk_size: int = 800
    chunk_overlap: int = 150

    # --- Retrieval ---
    retrieve_k: int = 20  # candidates from vector search
    rerank_top_n: int = 5  # kept after cross-encoder reranking
    # Cross-encoder scores are sigmoid-normalised to [0, 1]. If the best chunk scores below this,
    # we treat the question as unanswerable and skip the LLM call entirely. Kept low on purpose: it
    # only filters clearly off-topic questions; borderline cases are left to the LLM's own refusal.
    # (Dialectal Arabic used to score ~0.01 on correct passages; rewriting it to MSA before retrieval
    # lifted that to ~0.7 — see llm.condense_question.)
    min_relevance: float = field(default_factory=lambda: float(_env("MIN_RELEVANCE", "0.02")))

    # --- Summarisation (map-reduce) ---
    # Documents shorter than this (in chars) are summarised in a single call.
    single_pass_char_limit: int = 24_000
    map_batch_chars: int = 12_000  # size of each "map" group of chunks

    # --- OCR ---
    ocr_languages: str = field(default_factory=lambda: _env("OCR_LANGUAGES", "ara+eng"))
    # Path to the tesseract binary. Empty = look on PATH, then next to the Python interpreter
    # (where `conda install -c conda-forge tesseract` puts it).
    tesseract_cmd: str = field(default_factory=lambda: _env("TESSERACT_CMD", ""))
    ocr_dpi: int = 300
    # A PDF page with fewer extractable characters than this is considered a scanned image.
    ocr_min_chars: int = 20

    # --- Storage (Supabase / pgvector, see supabase/schema.sql) ---
    # Logical namespace inside the tables, so the app and the eval suite can share one project.
    collection_name: str = field(default_factory=lambda: _env("SUPABASE_COLLECTION", "documents"))
    embedding_dim: int = 768  # must match vector(768) in supabase/schema.sql

    # --- Conversation memory ---
    history_turns: int = 6  # last N messages used for follow-up rewriting


settings = Settings()
