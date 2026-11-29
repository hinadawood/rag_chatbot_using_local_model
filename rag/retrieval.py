"""Retrieval: embed query -> top-k from ChromaDB -> CrossEncoder rerank."""
from dataclasses import dataclass
from functools import lru_cache

from sentence_transformers import CrossEncoder

from .config import Settings
from .llm import embed_texts
from .store import get_collection


@dataclass
class Retrieved:
    text: str
    source: str
    page: int
    distance: float          # cosine distance from ChromaDB (lower = closer)
    rerank_score: float | None = None  # CrossEncoder score (higher = better)


@lru_cache(maxsize=1)
def _reranker(model_name: str) -> CrossEncoder:
    # loaded once, reused for every query
    return CrossEncoder(model_name)

# Embed query and fetch top-k chunks from ChromaDB
def fetch_top_k(settings: Settings, query: str) -> list[Retrieved]:
    """Embed the query and return the top_k closest chunks."""
    vector = embed_texts(settings, [query], kind="query")[0]
    res = get_collection(settings).query(
        query_embeddings=[vector],
        n_results=settings.top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        Retrieved(doc, meta["source"], meta["page"], dist)
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]

# Rerank top-k chunks with the CrossEncoder
def rerank(settings: Settings, query: str, chunks: list[Retrieved]) -> list[Retrieved]:
    """Score (query, chunk) pairs with the CrossEncoder and keep the best rerank_keep."""
    if not chunks:
        return []
    scores = _reranker(settings.reranker_model).predict([(query, c.text) for c in chunks])
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = float(score)
    return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[: settings.rerank_keep]
