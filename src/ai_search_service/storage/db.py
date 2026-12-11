"""Postgres chat history. The only module that talks to Postgres.

The table is created from this file (CREATE TABLE IF NOT EXISTS), so there is no migration tool.
To change the table later, ALTER it by hand or add a migration tool then.

Create the table (safe to run again):  python -m ai_search_service.storage.db
"""
import logging
import time

import psycopg
from psycopg.types.json import Jsonb

from ai_search_service.core.config import settings
from ai_search_service.events.schema import ChatTurnEvent

log = logging.getLogger("rag.db")

# One row per /chat response; the columns mirror ChatTurnEvent (events/schema.py).
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chat_history (
    conversation_id     TEXT PRIMARY KEY,      -- dedup key: one row per /chat response
    session_id          TEXT NOT NULL,
    user_id             TEXT NOT NULL,         -- HMAC hash of the user id, NOT the raw UUID
    query               TEXT NOT NULL,
    answer              TEXT NOT NULL,
    rewritten_query     TEXT,                  -- set only for follow-ups
    metadata_filters    JSONB NOT NULL DEFAULT '[]',   -- [{"field": ..., "value": ...}]
    retrieved_chunks    JSONB,                 -- chunk metadata list; NULL = no search, [] = none found
    tool_calls          JSONB,                 -- placeholder, null for now
    semantic_cache_hit  BOOLEAN,               -- placeholder, null for now
    schema_version      INTEGER NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL,                  -- event time
    ingested_at         TIMESTAMPTZ NOT NULL DEFAULT now()     -- when the row was written
);
CREATE INDEX IF NOT EXISTS ix_chat_history_session_created ON chat_history (session_id, created_at);
CREATE INDEX IF NOT EXISTS ix_chat_history_user_created ON chat_history (user_id, created_at);
"""


def connect() -> psycopg.Connection:
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not set (see .env.example)")
    # also accept the SQLAlchemy-style "postgresql+psycopg://" prefix
    return psycopg.connect(settings.database_url.replace("postgresql+psycopg://", "postgresql://", 1))


def create_table() -> None:
    with connect() as conn:  # commits on exit
        conn.execute(CREATE_TABLE_SQL)


INSERT_SQL = """
INSERT INTO chat_history (conversation_id, session_id, user_id, query, answer, rewritten_query,
                          metadata_filters, retrieved_chunks, tool_calls, semantic_cache_hit,
                          schema_version, created_at)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (conversation_id) DO NOTHING
"""


def _jsonb(value):
    """JSONB parameter; None stays SQL NULL (so "no search" stays different from an empty list)."""
    return None if value is None else Jsonb(value)


def insert_chat_history(event: ChatTurnEvent) -> bool:
    """Save one event as one row. Returns True if a row was inserted, False if this conversation_id
    was already saved (a re-delivered Kafka message is ignored, not an error)."""
    e = event.model_dump()  # nested models become plain dicts, ready for JSONB
    start = time.perf_counter()
    with connect() as conn:  # commits on exit
        cur = conn.execute(INSERT_SQL, (
            e["conversation_id"], e["session_id"], e["user_id"], e["query"], e["answer"],
            e["rewritten_query"], _jsonb(e["metadata_filters"]), _jsonb(e["retrieved_chunks"]),
            _jsonb(e["tool_calls"]), e["semantic_cache_hit"], e["schema_version"], e["created_at"],
        ))
        inserted = cur.rowcount == 1
    log.info("postgres insert %s table=chat_history conversation_id=%s ms=%.1f",
             "ok" if inserted else "skipped (already stored)", event.conversation_id,
             (time.perf_counter() - start) * 1000)
    return inserted


if __name__ == "__main__":
    create_table()
    print("chat_history table is ready")
