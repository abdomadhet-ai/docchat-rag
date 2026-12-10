"""VectorStore logic against an in-memory fake of the Supabase client (no network, no model download)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

import vectorstore
from chunking import Chunk
from vectorstore import VectorStore, VectorStoreError, ingest_file


@dataclass
class _Result:
    data: list[dict]


class _Query:
    def __init__(self, db: "FakeSupabase", table: str) -> None:
        self.db, self.table = db, table
        self.op, self.payload = "select", None
        self.filters: list[tuple[str, Any]] = []

    # builder methods used by VectorStore
    def select(self, *_a: Any) -> "_Query":
        return self

    def upsert(self, payload: Any) -> "_Query":
        self.op, self.payload = "upsert", payload
        return self

    def update(self, payload: dict) -> "_Query":
        self.op, self.payload = "update", payload
        return self

    def delete(self) -> "_Query":
        self.op = "delete"
        return self

    def eq(self, column: str, value: Any) -> "_Query":
        self.filters.append((column, value))
        return self

    def limit(self, *_a: Any) -> "_Query":
        return self

    def order(self, *_a: Any) -> "_Query":
        return self

    def range(self, *_a: Any) -> "_Query":
        return self

    def _match(self, row: dict) -> bool:
        return all(row.get(c) == v for c, v in self.filters)

    def execute(self) -> _Result:
        rows = self.db.tables[self.table]
        if self.table == "docchat_chunks" and self.op == "upsert" and self.db.fail_chunk_insert:
            raise RuntimeError("boom")
        if self.op == "upsert":
            for row in self.payload if isinstance(self.payload, list) else [self.payload]:
                rows.append(dict(row))
            return _Result([])
        if self.op == "update":
            for row in rows:
                if self._match(row):
                    row.update(self.payload)
            return _Result([])
        if self.op == "delete":
            deleted = [r for r in rows if self._match(r)]
            self.db.tables[self.table] = [r for r in rows if not self._match(r)]
            if self.table == "docchat_documents":  # emulate ON DELETE CASCADE
                for d in deleted:
                    self.db.tables["docchat_chunks"] = [
                        c for c in self.db.tables["docchat_chunks"]
                        if not (c["collection"] == d["collection"] and c["file_hash"] == d["file_hash"])
                    ]
            return _Result([])
        return _Result([dict(r) for r in rows if self._match(r)])


class _Rpc:
    def __init__(self, db: "FakeSupabase", params: dict) -> None:
        self.db, self.params = db, params

    def execute(self) -> _Result:
        self.db.rpc_calls.append(self.params)
        rows = [r for r in self.db.tables["docchat_chunks"] if r["collection"] == self.params["p_collection"]]
        if self.params["filter_hashes"]:
            rows = [r for r in rows if r["file_hash"] in self.params["filter_hashes"]]
        return _Result([{**r, "similarity": 0.9} for r in rows[: self.params["match_count"]]])


class FakeSupabase:
    def __init__(self) -> None:
        self.tables: dict[str, list[dict]] = {"docchat_documents": [], "docchat_chunks": []}
        self.rpc_calls: list[dict] = []
        self.fail_chunk_insert = False

    def table(self, name: str) -> _Query:
        return _Query(self, name)

    def rpc(self, name: str, params: dict) -> _Rpc:
        assert name == "docchat_match_chunks"
        return _Rpc(self, params)


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vectorstore, "embed_passages", lambda texts: [[0.0] * 768 for _ in texts])
    monkeypatch.setattr(vectorstore, "embed_query", lambda text: [0.0] * 768)


@pytest.fixture
def db() -> FakeSupabase:
    return FakeSupabase()


TXT = b"First sentence about pricing. Second sentence about support.\fPage two talks about refunds."


def test_ingest_stores_document_and_chunks(db: FakeSupabase) -> None:
    store = VectorStore("test", client=db)  # type: ignore[arg-type]
    result = ingest_file(store, "notes.txt", TXT)
    assert not result.already_indexed
    assert result.num_chunks == 2
    [doc] = store.list_documents()
    assert (doc.file_name, doc.num_chunks) == ("notes.txt", 2)
    pages = [c.page_number for c in store.get_document_chunks(result.file_hash)]
    assert pages == [1, 2]
    assert all(len(r["embedding"]) == 768 for r in db.tables["docchat_chunks"])


def test_same_file_is_not_embedded_twice(db: FakeSupabase, monkeypatch: pytest.MonkeyPatch) -> None:
    store = VectorStore("test", client=db)  # type: ignore[arg-type]
    ingest_file(store, "notes.txt", TXT)
    calls: list[int] = []
    monkeypatch.setattr(vectorstore, "embed_passages", lambda texts: calls.append(len(texts)) or [])
    again = ingest_file(store, "renamed.txt", TXT)  # same bytes, different name
    assert again.already_indexed
    assert calls == []
    assert len(db.tables["docchat_chunks"]) == 2


def test_collections_are_isolated(db: FakeSupabase) -> None:
    app_store = VectorStore("docchat_documents", client=db)  # type: ignore[arg-type]
    eval_store = VectorStore("eval", client=db)  # type: ignore[arg-type]
    ingest_file(eval_store, "notes.txt", TXT)
    assert app_store.list_documents() == []
    assert not app_store.has_document(eval_store.list_documents()[0].file_hash)


def test_search_passes_filters_to_rpc(db: FakeSupabase) -> None:
    store = VectorStore("test", client=db)  # type: ignore[arg-type]
    r = ingest_file(store, "notes.txt", TXT)
    hits = store.search("refunds?", k=20, file_hashes=[r.file_hash])
    assert len(hits) == 2 and isinstance(hits[0].chunk, Chunk)
    assert db.rpc_calls[-1]["filter_hashes"] == [r.file_hash]
    assert db.rpc_calls[-1]["p_collection"] == "test"
    store.search("anything", k=5)
    assert db.rpc_calls[-1]["filter_hashes"] is None


def test_failed_chunk_insert_rolls_back_document(db: FakeSupabase) -> None:
    store = VectorStore("test", client=db)  # type: ignore[arg-type]
    db.fail_chunk_insert = True
    with pytest.raises(VectorStoreError):
        ingest_file(store, "notes.txt", TXT)
    assert store.list_documents() == []  # a retry will re-index instead of being skipped


def test_summary_roundtrip_and_delete(db: FakeSupabase) -> None:
    store = VectorStore("test", client=db)  # type: ignore[arg-type]
    r = ingest_file(store, "notes.txt", TXT)
    assert store.get_summary(r.file_hash) is None
    store.save_summary(r.file_hash, "**Summary**")
    store.save_summary(r.file_hash, "**ملخص**", language="ar")
    assert store.get_summary(r.file_hash) == "**Summary**"
    assert store.get_summary(r.file_hash, "ar") == "**ملخص**"
    assert store.get_summary(r.file_hash, "en") is None
    store.delete_document(r.file_hash)
    assert store.list_documents() == [] and db.tables["docchat_chunks"] == []


def test_missing_credentials_give_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(VectorStoreError, match="SUPABASE_URL"):
        VectorStore("test")
