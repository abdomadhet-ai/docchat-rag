"""Two-stage retrieval: dense search (top-k) -> cross-encoder rerank (top-n) -> relevance gate."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

from config import settings
from vectorstore import RetrievedChunk, VectorStore

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)  # reranked, best first
    candidates: int = 0  # how many came back from the vector search

    @property
    def top_score(self) -> float:
        return max((c.rerank_score or 0.0 for c in self.chunks), default=0.0)

    @property
    def answerable(self) -> bool:
        """False when nothing retrieved is plausibly relevant — the LLM is then not called at all."""
        return bool(self.chunks) and self.top_score >= settings.min_relevance


@lru_cache(maxsize=1)
def get_reranker(model_name: str = settings.reranker_model) -> "CrossEncoder":
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker %s", model_name)
    model = CrossEncoder(model_name, max_length=settings.reranker_max_length)
    if settings.reranker_int8 and str(model.model.device) == "cpu":
        import torch

        model.model = torch.quantization.quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8)
        logger.info("Reranker quantised to int8 for CPU inference")
    return model


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def rerank(query: str, candidates: list[RetrievedChunk], top_n: int) -> list[RetrievedChunk]:
    if not candidates:
        return []
    model = get_reranker()
    raw = model.predict([(query, c.chunk.text) for c in candidates], show_progress_bar=False)
    scores = [float(s) for s in raw]
    # Depending on the sentence-transformers version, predict() returns logits or probabilities.
    # Normalise to [0, 1] so the relevance threshold means the same thing everywhere.
    if any(s < 0.0 or s > 1.0 for s in scores):
        scores = [_sigmoid(s) for s in scores]
    for candidate, score in zip(candidates, scores):
        candidate.rerank_score = score
    return sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_n]


def retrieve(
    store: VectorStore,
    query: str,
    file_hashes: list[str] | None = None,
    k: int | None = None,
    top_n: int | None = None,
    use_reranker: bool = True,
) -> RetrievalResult:
    k = k or settings.retrieve_k
    top_n = top_n or settings.rerank_top_n
    candidates = store.search(query, k=k, file_hashes=file_hashes)
    if use_reranker:
        ranked = rerank(query, candidates, top_n)
    else:
        ranked = candidates[:top_n]
        for c in ranked:  # fall back to cosine similarity for the relevance gate
            c.rerank_score = c.vector_score
    return RetrievalResult(query=query, chunks=ranked, candidates=len(candidates))
