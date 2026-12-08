"""Vertex AI client: text generation, query embedding, and the search-decision calls."""
import json
import logging
import re
from typing import TYPE_CHECKING, NamedTuple

from fastapi import HTTPException
from google import genai
from google.genai import types

from rag_chatbot.config import (EMBED_MODEL, FOLLOWUP_PAIRS, GCP_LOCATION, GCP_PROJECT, GEMINI_MODEL,
                                LLM_RETRIES)
from rag_chatbot.prompts import (ANSWER_PROMPT, FOLLOWUP_DECISION_PROMPT, KB_LANGUAGES,
                                 SEARCH_DECISION_PROMPT, fill)
from rag_chatbot.session_store import format_history

if TYPE_CHECKING:  # annotation only: api.py imports this module, so a runtime import would be circular
    from rag_chatbot.api import Timings

log = logging.getLogger("rag.timing")

llm = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)


# ---------- Gemini ----------
async def gemini(prompt: str, temperature: float = 0.2) -> str:
    resp = await llm.aio.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature))
    return (resp.text or "").strip()


# ---------- Embeddings ----------
async def dense_embed(text: str) -> list[float]:
    resp = await llm.aio.models.embed_content(
        model=EMBED_MODEL, contents=[text],
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"))
    return resp.embeddings[0].values


# ---------- LLM decision calls: search or not, rewritten query, metadata filters ----------
class SearchDecision(NamedTuple):
    search_flag: bool
    response: str                # reply to send when search_flag is False
    filters: dict                # Qdrant payload filters, e.g. {"language": "Hindi"}; {} when none
    rewritten_query: str = ""    # query to search and answer with; "" when search_flag is False
    is_follow_up: bool = False


def _clean_filters(raw: object) -> dict:
    """Keep only filters we support, with values that exist in the data."""
    lang = raw.get("language") if isinstance(raw, dict) else None
    match = next((l for l in KB_LANGUAGES if isinstance(lang, str) and l.lower() == lang.strip().lower()), None)
    return {"language": match} if match else {}


def _as_bool(value: object) -> bool:
    return value.strip().lower() == "true" if isinstance(value, str) else bool(value)


async def _ask_json(prompt: str, parse):
    """Call the LLM and parse its JSON reply with `parse`, retrying up to LLM_RETRIES times.
    A call error, unreadable JSON or invalid fields all count as a failed attempt.
    After the last attempt the request fails with HTTP 500 (internal error)."""
    last: Exception | None = None
    for attempt in range(1, LLM_RETRIES + 2):
        try:
            raw = await gemini(prompt, temperature=0.0)
            return parse(json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group()))
        except Exception as exc:
            last = exc
            log.warning("llm decision attempt %d/%d failed: %r", attempt, LLM_RETRIES + 1, exc)
    raise HTTPException(status_code=500, detail="Internal error: could not process the question.") from last


async def decide_search(query: str) -> SearchDecision:
    """New session: one LLM call on the query alone (no history)."""
    prompt = fill(SEARCH_DECISION_PROMPT, languages=", ".join(KB_LANGUAGES), query=query)

    def parse(data: dict) -> SearchDecision:
        flag = _as_bool(data["search_flag"])
        response = str(data.get("response") or "").strip()
        if not flag and not response:
            raise ValueError("search_flag is false but response is empty")
        return SearchDecision(flag, response, _clean_filters(data.get("filters")) if flag else {},
                              query if flag else "")

    return await _ask_json(prompt, parse)


async def decide_followup(history: list[dict], query: str) -> SearchDecision:
    """Existing session: one LLM call on the last Q&A pairs + the latest message."""
    prompt = fill(FOLLOWUP_DECISION_PROMPT, languages=", ".join(KB_LANGUAGES),
                  history=format_history(history) or "(none)", query=query)

    def parse(data: dict) -> SearchDecision:
        follow_up = _as_bool(data["is_follow_up"])
        flag = _as_bool(data["search_flag"])
        response = str(data.get("response") or "").strip()
        rewritten = str(data.get("rewritten_query") or "").strip()
        if not flag and not response:
            raise ValueError("search_flag is false but response is empty")
        if flag and follow_up and not rewritten:
            raise ValueError("follow-up needs a rewritten_query")
        # A new question is searched exactly as typed, whatever the model wrote.
        search_query = rewritten if follow_up else query
        return SearchDecision(flag, response, _clean_filters(data.get("filters")) if flag else {},
                              search_query if flag else "", follow_up)

    return await _ask_json(prompt, parse)


# ---------- Answer ----------
def chunk_header(payload: dict) -> str:
    """Metadata line shown before each chunk: the text itself does not say course/type/language."""
    fields = (("Course", payload.get("course_name")), ("Name", payload.get("name")),
              ("Type", payload.get("contentType")), ("Language", payload.get("language")))
    return " | ".join(f"{k}: {str(v).strip()}" for k, v in fields if v and str(v).strip())


async def generate(query: str, history: list[dict], docs: list[dict], t: "Timings",
                   filters: dict | None = None) -> str:
    context = "\n\n".join(f"[{i + 1}] {chunk_header(d['payload'])}\n{d['text']}"
                          for i, d in enumerate(docs)) or "(no results)"
    filter_note = ""
    if filters:
        filter_note = ("Search filters applied: " + ", ".join(f"{k} = {v}" for k, v in filters.items()) +
                       ". Every item in the Context already matches these filters.\n\n")
    prompt = fill(ANSWER_PROMPT, filter_note=filter_note, context=context,
                  history=format_history(history) or "(none)", query=query)
    t.info["prompt_chars"] = len(prompt)
    with t.step("generate"):
        answer = await gemini(prompt)
    t.info["answer_chars"] = len(answer)
    return answer
