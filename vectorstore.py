"""Embeddings (multilingual-e5) + Supabase (Postgres/pgvector) storage, deduplicated by file hash.

Schema: supabase/schema.sql. Vector search runs in Postgres through the `docchat_match_chunks` RPC.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from chunking import Chunk
from config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from supabase import Client

logger = logging.getLogger(__name__)

_INSERT_BATCH = 100  # rows per insert request; 768-dim vectors make each row ~15 KB of JSON
_PAGE_SIZE = 1000  # PostgREST's default max rows per response


class VectorStoreError(Exception):
    """Raised with a message that is safe to show directly to the end user."""


@dataclass
class RetrievedChunk:
    chunk: Chunk
    vector_score: float  # cosine similarity from the vector search
    rerank_score: float | None = None  # cross-encoder relevance in [0, 1], set by retrieval.py


@dataclass(frozen=True)
class StoredDocument:
    file_name: str
    file_hash: str
    num_chunks: int


# ---------------------------------------------------------------------------- embeddings


@lru_cache(maxsize=2)
def get_embedder(model_name: str = settings.embedding_model) -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s", model_name)
    return SentenceTransformer(model_name)


def embed_passages(texts: list[str]) -> list[list[float]]:
    vectors = get_embedder().encode(
        [settings.passage_prefix + t for t in texts],
        batch_size=32,
        normalize_embeddings=True,  # cosine similarity == dot product
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return get_embedder().encode(
        settings.query_prefix + text, normalize_embeddings=True, show_progress_bar=False
    ).tolist()


# ---------------------------------------------------------------------------- Supabase store


def _create_client() -> "Client":
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_KEY") or "").strip()
    if not url or not key:
        raise VectorStoreError(
            "Supabase is not configured: set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env. "
            "· إعدادات Supabase مش موجودة في ملف .env."
        )
    from supabase import create_client

    try:
        return create_client(url, key)
    except Exception as exc:  # invalid URL / key format
        raise VectorStoreError(f"Could not connect to Supabase: {exc} · مش قادر أتصل بـ Supabase.") from exc


class VectorStore:
    def __init__(self, collection_name: str | None = None, client: "Client | None" = None) -> None:
        self.collection = collection_name or settings.collection_name
        self._db = client or _create_client()

    def _run(self, query: Any, action: str) -> Any:
        """Execute a PostgREST query, translating failures into user-facing errors."""
        try:
            return query.execute()
        except Exception as exc:
            logger.exception("Supabase %s failed", action)
            message = getattr(exc, "message", None) or str(exc)
            hint = ""
            if "does not exist" in message or "Could not find" in message or "PGRST202" in message:
                hint = " Did you run supabase/schema.sql in the SQL editor?"
            elif "Invalid API key" in message or "JWT" in message:
                hint = " Check SUPABASE_SERVICE_ROLE_KEY."
            raise VectorStoreError(f"Database error while trying to {action}: {message}.{hint}") from exc

    # ------------------------------------------------------------------ writes

    def has_document(self, file_hash: str) -> bool:
        res = self._run(
            self._db.table("docchat_documents").select("file_hash").eq("collection", self.collection).eq("file_hash", file_hash).limit(1),
            "look up the document",
        )
        return bool(res.data)

    def add_document(self, file_name: str, file_hash: str, chunks: list[Chunk]) -> int:
        """Store a document row plus its embedded chunks. Rolls back the document on failure."""
        embeddings = embed_passages([c.text for c in chunks]) if chunks else []
        self._run(
            self._db.table("docchat_documents").upsert(
                {"collection": self.collection, "file_hash": file_hash, "file_name": file_name, "num_chunks": len(chunks)}
            ),
            "save the document",
        )
        rows = [
            {
                "id": f"{self.collection}:{c.chunk_id}",
                "collection": self.collection,
                "file_hash": c.file_hash,
                "file_name": c.file_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "content": c.text,
                "embedding": emb,
            }
            for c, emb in zip(chunks, embeddings)
        ]
        try:
            for start in range(0, len(rows), _INSERT_BATCH):
                self._run(self._db.table("docchat_chunks").upsert(rows[start : start + _INSERT_BATCH]), "save chunks")
        except VectorStoreError:
            # Don't leave a half-indexed document that would be "deduplicated" forever.
            self.delete_document(file_hash)
            raise
        return len(rows)

    def delete_document(self, file_hash: str) -> None:
        # Chunks are removed by the ON DELETE CASCADE foreign key.
        self._run(
            self._db.table("docchat_documents").delete().eq("collection", self.collection).eq("file_hash", file_hash),
            "delete the document",
        )

    def save_summary(self, file_hash: str, summary: str, language: str = "auto") -> None:
        """Cache a summary per language ("auto", "ar", "en") as JSON in documents.summary."""
        summaries = self._load_summaries(file_hash)
        summaries[language] = summary
        self._run(
            self._db.table("docchat_documents")
            .update({"summary": json.dumps(summaries, ensure_ascii=False)})
            .eq("collection", self.collection)
            .eq("file_hash", file_hash),
            "save the summary",
        )

    def clear(self) -> None:
        """Remove every document in this collection (used by the eval suite)."""
        self._run(self._db.table("docchat_documents").delete().eq("collection", self.collection), "clear the collection")

    # ------------------------------------------------------------------ reads

    def get_summary(self, file_hash: str, language: str = "auto") -> str | None:
        return self._load_summaries(file_hash).get(language)

    def _load_summaries(self, file_hash: str) -> dict[str, str]:
        res = self._run(
            self._db.table("docchat_documents").select("summary").eq("collection", self.collection).eq("file_hash", file_hash).limit(1),
            "load the summary",
        )
        raw = res.data[0].get("summary") if res.data else None
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {"auto": str(raw)}
        except json.JSONDecodeError:  # plain-text summary from an older version
            return {"auto": raw}

    def list_documents(self) -> list[StoredDocument]:
        res = self._run(
            self._db.table("docchat_documents").select("file_name,file_hash,num_chunks").eq("collection", self.collection).order("file_name"),
            "list documents",
        )
        return [StoredDocument(r["file_name"], r["file_hash"], r["num_chunks"]) for r in res.data]

    def get_document_chunks(self, file_hash: str) -> list[Chunk]:
        """All chunks of one document in reading order (used for summarisation)."""
        rows: list[dict] = []
        while True:
            res = self._run(
                self._db.table("docchat_chunks")
                .select("file_name,file_hash,page_number,chunk_index,content")
                .eq("collection", self.collection)
                .eq("file_hash", file_hash)
                .order("chunk_index")
                .range(len(rows), len(rows) + _PAGE_SIZE - 1),
                "load document chunks",
            )
            rows.extend(res.data)
            if len(res.data) < _PAGE_SIZE:
                break
        return [_to_chunk(r) for r in rows]

    def search(self, query: str, k: int, file_hashes: list[str] | None = None) -> list[RetrievedChunk]:
        res = self._run(
            self._db.rpc(
                "docchat_match_chunks",
                {
                    "query_embedding": embed_query(query),
                    "match_count": k,
                    "p_collection": self.collection,
                    "filter_hashes": file_hashes or None,
                },
            ),
            "search the documents",
        )
        return [RetrievedChunk(chunk=_to_chunk(r), vector_score=float(r["similarity"])) for r in res.data]


def _to_chunk(row: dict) -> Chunk:
    return Chunk(
        text=row["content"],
        file_name=str(row["file_name"]),
        file_hash=str(row["file_hash"]),
        page_number=int(row["page_number"]),
        chunk_index=int(row["chunk_index"]),
    )


# ---------------------------------------------------------------------------- ingestion pipeline


@dataclass(frozen=True)
class IngestResult:
    file_name: str
    file_hash: str
    num_chunks: int
    already_indexed: bool
    ocr_pages: int = 0


def ingest_file(store: VectorStore, file_name: str, data: bytes) -> IngestResult:
    """Load -> chunk -> embed -> store. Skips the expensive part if the exact file was seen before.

    Raises loaders.DocumentLoadError (bad input) or VectorStoreError (database), both user-facing.
    """
    from chunking import chunk_document
    from loaders import compute_hash, load_document

    file_hash = compute_hash(data)
    if store.has_document(file_hash):
        existing = next((d for d in store.list_documents() if d.file_hash == file_hash), None)
        return IngestResult(file_name, file_hash, existing.num_chunks if existing else 0, already_indexed=True)

    doc = load_document(file_name, data)
    chunks = chunk_document(doc)
    store.add_document(doc.file_name, file_hash, chunks)
    return IngestResult(file_name, file_hash, len(chunks), already_indexed=False, ocr_pages=doc.ocr_pages)
