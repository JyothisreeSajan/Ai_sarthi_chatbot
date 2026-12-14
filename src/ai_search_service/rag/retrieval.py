"""Hybrid retrieval in one function: embed query (dense + sparse) -> Qdrant RRF search -> top-K.
The only module that talks to Qdrant."""
from typing import TYPE_CHECKING

from fastembed import SparseTextEmbedding
from google.genai import types
from qdrant_client import AsyncQdrantClient, models

from ai_search_service.core.config import COLLECTION, EMBED_MODEL, FETCH_K, QDRANT_API_KEY, QDRANT_URL, TOP_K
from ai_search_service.rag.genai_client import genai_client

if TYPE_CHECKING:  # annotation only: api.py imports this module, so a runtime import would be circular
    from ai_search_service.api import Timings

qdrant = AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# Loaded once at startup by load_models() (called from the app lifespan)
sparse_model: SparseTextEmbedding


def load_models():
    global sparse_model
    sparse_model = SparseTextEmbedding("Qdrant/bm25")


async def retrieve(query: str, t: "Timings", filters: dict | None = None) -> list[dict]:
    """Query -> dense embed (Vertex) + sparse embed (BM25) -> Qdrant hybrid search (RRF, filtered)
    -> top TOP_K chunks."""
    # 1. Dense embedding
    with t.step("dense_embed"):
        resp = await genai_client.aio.models.embed_content(
            model=EMBED_MODEL, contents=[query],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"))
        dense = resp.embeddings[0].values

    # 2. Sparse (BM25) embedding
    with t.step("sparse_embed"):
        s = next(iter(sparse_model.query_embed(query)))
        sparse = models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())

    # 3. Hybrid search. The filter goes inside each Prefetch so Qdrant applies it while searching.
    #    contentType is never dropped: "list courses" with no matching course is "not found",
    #    not a list of resources.
    must = [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in (filters or {}).items()]
    qfilter = models.Filter(must=must) if must else None
    with t.step("qdrant"):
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
    docs = [{"id": p.id, "text": p.payload.get("content", ""), "payload": p.payload,
             "score": float(p.score)}  # Qdrant's RRF score
            for p in res.points]
    t.info["docs_fetched"] = len(docs)

    # Docs are already ordered by Qdrant RRF fusion.
    return docs[:TOP_K]
