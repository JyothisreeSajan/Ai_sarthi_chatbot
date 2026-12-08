"""Simple RAG chatbot POC.

Flow: user query
      -> new session:      one LLM call (search_flag, response, metadata filters), no history
      -> existing session: last 2 Q&A pairs (Redis) -> one LLM call (is_follow_up, search_flag,
                           rewritten_query, metadata filters, response)
      -> search_flag false: return the LLM response
      -> search_flag true:  embed (dense + sparse) -> Qdrant hybrid search (RRF, metadata-filtered)
                            -> cross-encoder rerank -> Gemini -> response
"""
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from rag_chatbot import retrieval, session_store
from rag_chatbot.config import FOLLOWUP_PAIRS, PREVIOUS_SESSIONS_LIMIT
from rag_chatbot.detection.intent import DEFAULT_RESPONSES, Intent, detect_intent
from rag_chatbot.detection.route import detect_route
from rag_chatbot.llm import decide_followup, decide_search, generate

# uvicorn only configures its own loggers, so set up the root logger for our timing lines.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
timing_log = logging.getLogger("rag.timing")


@asynccontextmanager
async def lifespan(_: FastAPI):
    retrieval.load_models()
    yield


app = FastAPI(title="RAG chatbot POC", lifespan=lifespan)


class ChatRequest(BaseModel):
    user_id: str
    session_id: str
    query: str


# ---------- Timing metrics ----------
class Timings:
    """Per-request step durations (ms) plus context fields, logged as one key=value line."""

    def __init__(self, req: "ChatRequest"):
        self.request_id = uuid.uuid4().hex[:8]
        self.req = req
        self.start = time.perf_counter()
        self.steps: dict[str, float] = {}
        self.info: dict[str, object] = {"outcome": "error"}  # overwritten once the request finishes normally

    @contextmanager
    def step(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.steps[f"{name}_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    def log(self):
        fields = {
            "request_id": self.request_id, "user": self.req.user_id, "session": self.req.session_id,
            "outcome": self.info.pop("outcome"),
            "total_ms": round((time.perf_counter() - self.start) * 1000, 1),
            **self.steps, **self.info,
        }
        timing_log.info("chat_timing " + " ".join(f"{k}={_fmt(v)}" for k, v in fields.items()))


def _fmt(value: object) -> str:
    text = str(value)
    return json.dumps(text) if not text or any(c.isspace() or c in '="' for c in text) else text


# ---------- API ----------
@app.post("/chat")
async def chat(req: ChatRequest):
    t = Timings(req)
    try:
        return await _chat(req, t)
    finally:
        t.log()  # always logged, including fast paths and errors


async def _chat(req: ChatRequest, t: Timings):
    with t.step("intent"):
        intent = detect_intent(req.query)
    if intent is not Intent.QUESTION:
        # Small talk: skip LLM and retrieval, and don't save it to chat history.
        t.info["outcome"] = "small_talk"
        return {"answer": DEFAULT_RESPONSES[intent], "intent": intent.value, "route": None,
                "rewritten_query": None, "sources": []}

    with t.step("route"):
        route = detect_route(req.query)
    if route.action == "respond":
        # Account/certificate/progress/... questions: fixed reply, no LLM, retrieval or history.
        t.info["outcome"] = "route_respond"
        return {"answer": route.response, "intent": intent.value, "route": route.handler,
                "rewritten_query": None, "sources": []}

    with t.step("session_check"):
        await session_store.assert_session_access(req.user_id, req.session_id)
        new_session = await session_store.is_new_session(req.session_id)
    t.info["new_session"] = new_session

    if new_session:
        # First question of a session: no history to use.
        t.info["history_msgs"] = 0
        with t.step("search_decision"):
            decision = await decide_search(req.query)
    else:
        # Existing session: last 2 Q&A pairs; one call decides follow-up / search / rewrite / filters.
        with t.step("history_load"):
            history = await session_store.load_history(req.session_id, FOLLOWUP_PAIRS * 2)
        t.info["history_msgs"] = len(history)
        with t.step("followup_decision"):
            decision = await decide_followup(history, req.query)
        t.info["is_follow_up"] = decision.is_follow_up
    t.info["search_flag"] = decision.search_flag
    t.info["filters"] = decision.filters
    if not decision.search_flag:
        # LLM replied itself: no retrieval, no generate call, turn not saved (like small talk).
        t.info["outcome"] = "no_search"
        return {"answer": decision.response, "intent": intent.value, "route": route.handler,
                "rewritten_query": None, "sources": []}

    search_query, filters = decision.rewritten_query, decision.filters
    with t.step("retrieve"):  # rollup of dense_embed + sparse_embed + qdrant + rerank
        docs = await retrieval.retrieve(search_query, t, filters)
    t.info["docs_reranked"] = len(docs)
    # links that went into the LLM context (chunks without an artifactUrl are skipped)
    t.info["artifact_urls"] = [u for d in docs if (u := str(d["payload"].get("artifactUrl") or "").strip())]
    # only tell the model about filters the search really kept (language is dropped on a retry)
    applied = t.info.get("filters_applied", filters)
    # generate gets the (rewritten) query and no history: the query already carries the context
    answer = await generate(search_query, [], docs, t, applied)
    with t.step("save_turn"):
        await session_store.save_turn(req.user_id, req.session_id, req.query, answer)
    t.info["outcome"] = "answered"
    return {
        "answer": answer,
        "intent": intent.value,
        "route": route.handler,
        "rewritten_query": search_query,
        "sources": [{"id": d["id"], "score": d["score"], "payload": d["payload"]} for d in docs],
    }


@app.get("/users/{user_id}/sessions")
async def list_previous_sessions(user_id: str):
    """Latest PREVIOUS_SESSIONS_LIMIT sessions for this user, newest first."""
    sessions = await session_store.list_recent_sessions(user_id, PREVIOUS_SESSIONS_LIMIT)
    return {"limit": PREVIOUS_SESSIONS_LIMIT, "sessions": sessions}


@app.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str, user_id: str):
    """Full message list of one session. 404 if missing or owned by someone else."""
    if await session_store.session_owner(session_id) != user_id:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": await session_store.load_messages(session_id)}
