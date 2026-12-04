"""Simple RAG chatbot POC.

Flow: user query -> load history (Redis) -> rewrite query -> embed (dense + sparse)
      -> Qdrant hybrid search (RRF) -> cross-encoder rerank -> Gemini -> response
"""
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastembed import SparseTextEmbedding
from google import genai
from google.genai import types
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient, models
from sentence_transformers import CrossEncoder

from intent_detection import DEFAULT_RESPONSES, Intent, detect_intent
from route_detection import detect_route

load_dotenv()

COLLECTION = os.environ["COLLECTION_NAME"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemma-4-26b-a4b-it-maas")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-multilingual-embedding-002")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_MAX_LEN = int(os.getenv("RERANK_MAX_LEN", "256"))  # tokens per doc; CPU cost grows fast with this
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "10"))
HISTORY_TTL = int(os.getenv("HISTORY_TTL_SECONDS", "86400"))
FETCH_K, TOP_K = 20, 5

# Number of previous sessions shown in the "Previous sessions" list.
# Display size only, not a cap: users can still create any number of sessions.
# Change this value here to show more or fewer.
PREVIOUS_SESSIONS_LIMIT = 3
TITLE_MAX_CHARS = 40

rds = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)
qdrant = AsyncQdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY") or None)
llm = genai.Client(vertexai=True, project=os.environ["GCP_PROJECT"],
                   location=os.getenv("GCP_LOCATION", "us-central1"))

# Loaded once at startup (see lifespan)
sparse_model: SparseTextEmbedding
reranker: CrossEncoder


@asynccontextmanager
async def lifespan(_: FastAPI):
    global sparse_model, reranker
    sparse_model = SparseTextEmbedding("Qdrant/bm25")
    reranker = CrossEncoder(RERANK_MODEL, max_length=RERANK_MAX_LEN)
    yield


app = FastAPI(title="RAG chatbot POC", lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    query: str


# ---------- Redis chat history ----------
# user:{user_id}:recent_sessions -> ZSET  session_id scored by last-active epoch
# session:{session_id}:meta      -> HASH  {user_id, title, created_at, last_active}
# session:{session_id}:messages  -> LIST  JSON {role, content}
def _recent_key(user_id: str) -> str:
    return f"user:{user_id}:recent_sessions"


def _meta_key(session_id: str) -> str:
    return f"session:{session_id}:meta"


def _messages_key(session_id: str) -> str:
    return f"session:{session_id}:messages"


def make_title(query: str) -> str:
    text = " ".join(query.split())
    return text if len(text) <= TITLE_MAX_CHARS else text[:TITLE_MAX_CHARS - 1] + "…"


async def session_owner(session_id: str) -> str | None:
    return await rds.hget(_meta_key(session_id), "user_id")


async def assert_session_access(user_id: str, session_id: str):
    """A brand-new (or legacy, meta-less) session is allowed; one owned by someone else is not."""
    owner = await session_owner(session_id)
    if owner is not None and owner != user_id:
        raise HTTPException(status_code=403, detail="Session belongs to another user")


async def load_history(session_id: str) -> list[dict]:
    raw = await rds.lrange(_messages_key(session_id), -HISTORY_TURNS, -1)
    return [json.loads(m) for m in raw]


async def save_turn(user_id: str, session_id: str, query: str, answer: str):
    now = time.time()
    msgs, meta, recent = _messages_key(session_id), _meta_key(session_id), _recent_key(user_id)
    async with rds.pipeline(transaction=True) as pipe:
        pipe.rpush(msgs, json.dumps({"role": "user", "content": query}),
                   json.dumps({"role": "assistant", "content": answer}))
        # set once, on the first saved turn (small talk is never saved, so this is a real question)
        pipe.hsetnx(meta, "user_id", user_id)
        pipe.hsetnx(meta, "title", make_title(query))
        pipe.hsetnx(meta, "created_at", now)
        pipe.hset(meta, "last_active", now)
        # index + prune index entries whose data has already expired
        pipe.zadd(recent, {session_id: now})
        pipe.zremrangebyscore(recent, "-inf", now - HISTORY_TTL)
        for key in (msgs, meta, recent):
            pipe.expire(key, HISTORY_TTL)
        await pipe.execute()


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history)


# ---------- Gemini ----------
async def gemini(prompt: str, temperature: float = 0.2) -> str:
    resp = await llm.aio.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature))
    return (resp.text or "").strip()


async def rewrite_query(query: str, history: list[dict]) -> str:
    if not history:
        return query
    prompt = (
        "Rewrite the user's latest question as a single standalone search query, using the "
        "conversation for context. Keep the original language. Output only the query.\n\n"
        f"Conversation:\n{format_history(history)}\n\nLatest question: {query}\n\nStandalone query:"
    )
    return await gemini(prompt, temperature=0.0) or query


# ---------- Embeddings ----------
async def dense_embed(text: str) -> list[float]:
    resp = await llm.aio.models.embed_content(
        model=EMBED_MODEL, contents=[text],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"))
    return resp.embeddings[0].values


def sparse_embed(text: str) -> models.SparseVector:
    s = next(iter(sparse_model.query_embed(text)))
    return models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())


# ---------- Hybrid search + rerank ----------
async def retrieve(query: str) -> list[dict]:
    dense = await dense_embed(query)
    sparse = sparse_embed(query)
    res = await qdrant.query_points(
        collection_name=COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=FETCH_K),
            models.Prefetch(query=sparse, using="sparse", limit=FETCH_K),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=FETCH_K,
        with_payload=True,
    )
    docs = [{"id": p.id, "text": p.payload.get("text", ""), "payload": p.payload} for p in res.points]
    if not docs:
        return []
    # CPU-bound: run in a thread so it doesn't block the event loop
    scores = await asyncio.to_thread(reranker.predict, [(query, d["text"]) for d in docs])
    for d, s in zip(docs, scores):
        d["score"] = float(s)
    return sorted(docs, key=lambda d: d["score"], reverse=True)[:TOP_K]


async def generate(query: str, history: list[dict], docs: list[dict]) -> str:
    context = "\n\n".join(f"[{i + 1}] {d['text']}" for i, d in enumerate(docs)) or "(no results)"
    prompt = (
        "You are the Karmayogi Bharat learning assistant. You answer content-related queries about "
        "courses on the Karmayogi Bharat platform, such as which courses are available and what a "
        "particular course contains.\n\n"
        "Rules:\n"
        "1. Answer ONLY from the Context below, which is retrieved from the platform's course database. "
        "Never use outside knowledge and never guess or invent course names, modules, or other details.\n"
        "2. Read the Context together with the user's question and the conversation so far. Use only the "
        "relevant parts and combine them into one clear, logical answer. If the user names a course, "
        "answer about that course only.\n"
        "3. If the Context does not contain the course or information the user asked for, reply with "
        "exactly: \"I'm sorry, I couldn't fetch the information for that course right now. "
        "Please try again later.\" and nothing else.\n"
        "4. Be polite, concise and to the point. Use a short list when presenting several items, such as "
        "course contents. Do not mention the Context or how you got the information.\n"
        "5. Stay within Karmayogi Bharat course content and do not discuss anything else.\n"
        "6. Reply in the user's language.\n\n"
        f"Context:\n{context}\n\nConversation so far:\n{format_history(history) or '(none)'}\n\n"
        f"User: {query}\nAssistant:"
    )
    return await gemini(prompt)


# ---------- API ----------
@app.post("/chat")
async def chat(req: ChatRequest):
    intent = detect_intent(req.query)
    if intent is not Intent.QUESTION:
        # Small talk: skip LLM and retrieval, and don't save it to chat history.
        return {"answer": DEFAULT_RESPONSES[intent], "intent": intent.value, "route": None,
                "rewritten_query": None, "sources": []}

    route = detect_route(req.query)
    if route.action == "respond":
        # Account/certificate/progress/... questions: fixed reply, no LLM, retrieval or history.
        return {"answer": route.response, "intent": intent.value, "route": route.handler,
                "rewritten_query": None, "sources": []}

    await assert_session_access(req.user_id, req.session_id)

    history = await load_history(req.session_id)
    search_query = await rewrite_query(req.query, history)
    docs = await retrieve(search_query)
    answer = await generate(req.query, history, docs)
    await save_turn(req.user_id, req.session_id, req.query, answer)
    return {
        "answer": answer,
        "intent": intent.value,
        "route": route.handler,
        "rewritten_query": search_query,
        "sources": [{"id": d["id"], "score": d["score"], "payload": d["payload"]} for d in docs],
    }


@app.get("/users/{user_id}/sessions")
async def list_previous_sessions(user_id: str):
    """Latest PREVIOUS_SESSIONS_LIMIT sessions for this user, newest first (read from Redis)."""
    recent = _recent_key(user_id)
    await rds.zremrangebyscore(recent, "-inf", time.time() - HISTORY_TTL)
    ids = await rds.zrevrange(recent, 0, PREVIOUS_SESSIONS_LIMIT - 1)
    if not ids:
        return {"limit": PREVIOUS_SESSIONS_LIMIT, "sessions": []}
    async with rds.pipeline(transaction=False) as pipe:
        for sid in ids:
            pipe.hgetall(_meta_key(sid))
        metas = await pipe.execute()
    sessions = [
        {"session_id": sid, "title": m.get("title", ""), "last_active": float(m["last_active"])}
        for sid, m in zip(ids, metas) if m          # skip entries whose meta already expired
    ]
    return {"limit": PREVIOUS_SESSIONS_LIMIT, "sessions": sessions}


@app.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, user_id: str):
    """Full message list of one session. 404 if missing or owned by someone else."""
    if await session_owner(session_id) != user_id:
        raise HTTPException(status_code=404, detail="Session not found")
    raw = await rds.lrange(_messages_key(session_id), 0, -1)
    return {"session_id": session_id, "messages": [json.loads(m) for m in raw]}
