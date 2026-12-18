"""Redis chat history, and the shared Redis connection (`rds`). User profiles are cached in profile_store.py.

Every `user_id` argument here is the HMAC hash of the real user id (AuthenticatedUser.user_hash), never the
raw UUID, so nothing in Redis can be traced back to an iGOT user.

user:{user_id}:recent_sessions -> ZSET  session_id scored by last-active epoch
session:{session_id}:meta      -> HASH  {user_id, title, created_at, last_active}
session:{session_id}:messages  -> LIST  JSON {conversation_id, role, content}; only the last HISTORY_TURNS Q&A pairs are kept
"""
import json
import time

import redis.asyncio as aioredis
from fastapi import HTTPException

from ai_search_service.core.config import HISTORY_TTL, HISTORY_TURNS, REDIS_URL, TITLE_MAX_CHARS

rds = aioredis.from_url(REDIS_URL, decode_responses=True)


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


async def is_new_session(session_id: str) -> bool:
    """True when no turns are saved for this session (never used, or its history expired)."""
    return not await rds.exists(_messages_key(session_id))


async def load_history(session_id: str, limit: int = HISTORY_TURNS * 2) -> list[dict]:
    """Last `limit` messages (default: HISTORY_TURNS Q&A pairs, 2 messages each), oldest first."""
    raw = await rds.lrange(_messages_key(session_id), -limit, -1)
    return [json.loads(m) for m in raw]


async def load_messages(session_id: str) -> list[dict]:
    """Every message still stored for the session (the last HISTORY_TURNS pairs), oldest first."""
    raw = await rds.lrange(_messages_key(session_id), 0, -1)
    return [json.loads(m) for m in raw]


async def save_turn(user_id: str, session_id: str, conversation_id: str, query: str, answer: str):
    now = time.time()
    msgs, meta, recent = _messages_key(session_id), _meta_key(session_id), _recent_key(user_id)
    async with rds.pipeline(transaction=True) as pipe:
        pipe.rpush(msgs, json.dumps({"conversation_id": conversation_id, "role": "user", "content": query}),
                   json.dumps({"conversation_id": conversation_id, "role": "assistant", "content": answer}))
        # sliding window: keep only the last HISTORY_TURNS Q&A pairs (2 messages each), drop older ones
        pipe.ltrim(msgs, -HISTORY_TURNS * 2, -1)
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


async def list_recent_sessions(user_id: str, limit: int) -> list[dict]:
    """The user's latest `limit` sessions, newest first."""
    recent = _recent_key(user_id)
    await rds.zremrangebyscore(recent, "-inf", time.time() - HISTORY_TTL)
    ids = await rds.zrevrange(recent, 0, limit - 1)
    if not ids:
        return []
    async with rds.pipeline(transaction=False) as pipe:
        for sid in ids:
            pipe.hgetall(_meta_key(sid))
        metas = await pipe.execute()
    return [
        {"session_id": sid, "title": m.get("title", ""), "last_active": float(m["last_active"])}
        for sid, m in zip(ids, metas) if m          # skip entries whose meta already expired
    ]


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history)
