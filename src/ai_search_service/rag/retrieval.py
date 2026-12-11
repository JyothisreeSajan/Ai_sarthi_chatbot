"""Hybrid retrieval: dense + sparse query vectors, Qdrant RRF search, cross-encoder rerank.
The only module that talks to Qdrant."""
import asyncio
from typing import TYPE_CHECKING

from fastembed import SparseTextEmbedding
from qdrant_client import AsyncQdrantClient, models
from sentence_transformers import CrossEncoder

from ai_search_service.core.config import (COLLECTION, FETCH_K, QDRANT_API_KEY, QDRANT_URL, RERANK_MAX_LEN,
                                RERANK_MODEL, TOP_K)
from ai_search_service.rag.llm import dense_embed

if TYPE_CHECKING:  # annotation only: api.py imports this module, so a runtime import would be circular
    from ai_search_service.api import Timings

qdrant = AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# Loaded once at startup by load_models() (called from the app lifespan)
sparse_model: SparseTextEmbedding
reranker: CrossEncoder


def load_models():
    global sparse_model, reranker
    sparse_model = SparseTextEmbedding("Qdrant/bm25")
    # reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)  # RERANK DISABLED (slow on CPU)


def sparse_embed(text: str) -> models.SparseVector:
    s = next(iter(sparse_model.query_embed(text)))
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


def build_filter(filters: dict) -> models.Filter | None:
    must = [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in filters.items()]
    return models.Filter(must=must) if must else None


async def _hybrid_search(dense: list[float], sparse: models.SparseVector,
                         qfilter: models.Filter | None) -> list[dict]:
    # The filter goes inside each Prefetch so Qdrant applies it while searching (not after).
    res = await qdrant.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=FETCH_K, filter=qfilter),
            models.Prefetch(query=sparse, using="sparse", limit=FETCH_K, filter=qfilter),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=FETCH_K,
        with_payload=True,
    )
    # "score" is Qdrant's RRF score (used while the reranker is disabled)
    return [{"id": p.id, "text": p.payload.get("content", ""), "payload": p.payload, "score": float(p.score)}
            for p in res.points]


async def retrieve(query: str, t: "Timings", filters: dict | None = None) -> list[dict]:
    with t.step("dense_embed"):
        dense = await dense_embed(query)
    with t.step("sparse_embed"):
        sparse = sparse_embed(query)
    applied = dict(filters or {})
    with t.step("qdrant"):
        docs = await _hybrid_search(dense, sparse, build_filter(applied))
        if not docs and "language" in applied:
            # Language filter matched nothing: retry once without it (embeddings are reused, no extra LLM
            # call). contentType is never dropped: "list courses" with no matching course is "not found",
            # not a list of resources.
            applied.pop("language")
            t.info["filter_retry"] = True
            docs = await _hybrid_search(dense, sparse, build_filter(applied))
    t.info["filters_applied"] = applied  # the filters the returned docs really match (api.py tells the LLM)
    t.info["docs_fetched"] = len(docs)
    if not docs:
        return []
    # --- RERANK DISABLED: re-enable by uncommenting this block, the reranker load in load_models(),
    # --- and removing the fallback return below.
    # # CPU-bound: run in a thread so it doesn't block the event loop
    # with t.step("rerank"):
    #     scores = await asyncio.to_thread(reranker.predict, [(query, d["text"]) for d in docs])
    # for d, s in zip(docs, scores):
    #     d["score"] = float(s)
    # return sorted(docs, key=lambda d: d["score"], reverse=True)[:TOP_K]

    # Fallback while reranking is off: docs are already ordered by Qdrant RRF fusion.
    return docs[:TOP_K]
