"""Kafka event for one /chat turn: the contract between the chat API (producer) and the Postgres consumer.

One event is published per /chat response, whatever the outcome (answer, small talk, fixed route
reply, no-search reply). Both sides import this model, so the contract lives in one place.

Rules for changing it: add only optional fields (with a default) and bump EVENT_SCHEMA_VERSION for
anything that is not backward compatible.
"""
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

EVENT_SCHEMA_VERSION = 1


class MetadataFilter(BaseModel):
    """One filter the search applied, same shape as ChatResponse.metadata_filters."""
    field: str   # e.g. "language", "contentType"
    value: str


class RetrievedChunk(BaseModel):
    """One chunk that went into the answer. Metadata only: the chunk text stays in Qdrant, which
    keeps events small (Kafka's default message limit is about 1 MB)."""
    identifier: str | None = None
    name: str | None = None
    description: str | None = None
    content_type: str | None = None
    artifact_url: str | None = None
    mime_type: str | None = None
    content_start: str | int | float | None = None
    content_end: str | int | float | None = None
    similarity: float | None = None


class ChatTurnEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field name must fail loudly, not be dropped

    schema_version: int = EVENT_SCHEMA_VERSION
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))  # UTC, set by the producer

    # NOTE: this is the HMAC hash of the user id (AuthenticatedUser.user_hash), NOT the raw UUID.
    # It is the same value Redis uses. The raw id must never be put in an event.
    user_id: str
    session_id: str
    conversation_id: str  # unique per Q&A; the consumer uses it to ignore duplicate deliveries

    query: str   # the original query, not the rewritten one
    answer: str
    rewritten_query: str | None = None  # set only for follow-ups, so "not null" means "was a follow-up"
    metadata_filters: list[MetadataFilter] = []
    retrieved_chunks: list[RetrievedChunk] | None = None

    # Placeholders, always null until tool calling / a semantic cache exist. Kept so the event and
    # the Postgres columns already exist when those features arrive.
    tool_calls: dict | None = None
    semantic_cache_hit: bool | None = None
