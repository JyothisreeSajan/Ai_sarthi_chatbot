"""Vertex AI client: text generation, query embedding, and the search-decision calls."""
import json
import logging
import re
from typing import TYPE_CHECKING, NamedTuple

from fastapi import HTTPException
from google import genai
from google.genai import types

from ai_search_service.core.config import (EMBED_MODEL, GCP_LOCATION, GCP_PROJECT, GEMINI_MODEL,
                                LLM_RETRIES)
from ai_search_service.rag.prompts import (ANSWER_SYSTEM_PROMPT, ANSWER_USER_PROMPT, FOLLOWUP_SYSTEM_PROMPT,
                                 FOLLOWUP_USER_PROMPT, KB_CONTENT_TYPES, KB_LANGUAGES, SEARCH_SYSTEM_PROMPT,
                                 SEARCH_USER_PROMPT, fill)
from ai_search_service.storage.session_store import format_history

if TYPE_CHECKING:  # annotation only: api.py imports this module, so a runtime import would be circular
    from ai_search_service.api import Timings

log = logging.getLogger("rag.timing")

llm = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)


# ---------- Gemini ----------
async def gemini(prompt: str, system: str | None = None, temperature: float = 0.2) -> str:
    """`system` is the system instruction (static rules); `prompt` is the user turn (the variable data)."""
    resp = await llm.aio.models.generate_content(
        model=GEMINI_MODEL, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system, temperature=temperature))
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
    filters: dict                # Qdrant payload filters, e.g. {"language": "Hindi", "contentType": "Course"}; {} when none
    rewritten_query: str = ""    # query to search and answer with; "" when search_flag is False
    is_follow_up: bool = False


def _match_allowed(value: object, allowed: tuple[str, ...]) -> str | None:
    """The allowed value that `value` equals (ignoring case and spaces), else None."""
    return next((a for a in allowed if isinstance(value, str) and a.lower() == value.strip().lower()), None)


def _clean_filters(raw: object) -> dict:
    """Keep only filters we support, with values that exist in the data. This only validates the LLM's
    reply; whether a filter applies to the user's message is decided by the decision prompts."""
    if not isinstance(raw, dict):
        return {}
    checked = {"language": _match_allowed(raw.get("language"), KB_LANGUAGES),
               "contentType": _match_allowed(raw.get("contentType"), KB_CONTENT_TYPES)}
    return {k: v for k, v in checked.items() if v}


def _as_bool(value: object) -> bool:
    return value.strip().lower() == "true" if isinstance(value, str) else bool(value)


async def _ask_json(system: str, prompt: str, parse):
    """Call the LLM and parse its JSON reply with `parse`, retrying up to LLM_RETRIES times.
    A call error, unreadable JSON or invalid fields all count as a failed attempt.
    After the last attempt the request fails with HTTP 500 (internal error)."""
    last: Exception | None = None
    for attempt in range(1, LLM_RETRIES + 2):
        try:
            raw = await gemini(prompt, system=system, temperature=0.0)
            return parse(json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group()))
        except Exception as exc:
            last = exc
            log.warning("llm decision attempt %d/%d failed: %r", attempt, LLM_RETRIES + 1, exc)
    raise HTTPException(status_code=500, detail="Internal error: could not process the question.") from last


async def decide_search(query: str) -> SearchDecision:
    """New session: one LLM call on the query alone (no history)."""
    prompt = fill(SEARCH_USER_PROMPT, query=query)

    def parse(data: dict) -> SearchDecision:
        flag = _as_bool(data["search_flag"])
        response = str(data.get("response") or "").strip()
        if not flag and not response:
            raise ValueError("search_flag is false but response is empty")
        return SearchDecision(flag, response, _clean_filters(data.get("filters")) if flag else {},
                              query if flag else "")

    return await _ask_json(SEARCH_SYSTEM_PROMPT, prompt, parse)


async def decide_followup(history: list[dict], query: str) -> SearchDecision:
    """Existing session: one LLM call on the last Q&A pairs + the latest message."""
    prompt = fill(FOLLOWUP_USER_PROMPT, history=format_history(history) or "(none)", query=query)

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

    return await _ask_json(FOLLOWUP_SYSTEM_PROMPT, prompt, parse)


# ---------- Answer ----------
def chunk_header(payload: dict) -> str:
    """Metadata line shown before each chunk: the text itself does not say name/type/language/link."""
    fields = (("Name", payload.get("name")),
              ("Type", payload.get("contentType")), ("Language", payload.get("language")),
              ("Link", payload.get("artifactUrl")))
    return " | ".join(f"{k}: {str(v).strip()}" for k, v in fields if v and str(v).strip())


_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BARE_URL = re.compile(r"https?://[^\s)\]>]+")


def _norm(text: object) -> str:
    return " ".join(str(text or "").lower().split())


def enforce_links(answer: str, docs: list[dict]) -> tuple[str, int]:
    """The model must only use links from the Context, but it can invent one for an item that has none, or
    put one item's link on another. Remove any link that is not the retrieved artifactUrl of the item it is
    written for (the item's name stays). Returns the cleaned answer and how many links were removed."""
    urls: set[str] = set()
    names: dict[str, set[str]] = {}  # normalised item name -> its artifactUrls ("" when it has none)
    for d in docs:
        p = d["payload"]
        url = str(p.get("artifactUrl") or "").strip()
        if url:
            urls.add(url)
        if _norm(p.get("name")):
            names.setdefault(_norm(p["name"]), set()).add(url)
    removed = 0

    def md(m: re.Match) -> str:
        nonlocal removed
        text, url = m.group(1), m.group(2).rstrip(".,;")
        text_n = _norm(text)
        owners = [u for n, us in names.items() if n in text_n or text_n in n for u in us]
        # keep only a link the Context has, and (when the text names a known item) that item's own link
        if url in urls and (not owners or url in owners):
            return m.group(0)
        removed += 1
        return text

    def bare(m: re.Match) -> str:
        nonlocal removed
        if m.group(0).rstrip(".,;") in urls:
            return m.group(0)
        removed += 1
        return ""

    return _BARE_URL.sub(bare, _MD_LINK.sub(md, answer)), removed


LINK_LABEL = "Open course"
_LINK_OR_URL = re.compile(r"\[[^\]]+\]\(https?://[^)\s]+\)|https?://[^\s)\]>]+")


def linkify_urls(answer: str) -> str:
    """Turn each bare URL into a markdown link `[Open course](url)` so the frontend renders a clickable
    link under the course name. Links already written as markdown are left alone. Run this after
    enforce_links, so only retrieved artifactUrls are left to convert."""
    def repl(m: re.Match) -> str:
        text = m.group(0)
        if text.startswith("["):
            return text
        url = text.rstrip(".,;")  # sentence punctuation stays outside the link
        return f"[{LINK_LABEL}]({url}){text[len(url):]}"

    return _LINK_OR_URL.sub(repl, answer)


async def generate(query: str, history: list[dict], docs: list[dict], t: "Timings",
                   filters: dict | None = None) -> str:
    context = "\n\n".join(f"[{i + 1}] {chunk_header(d['payload'])}\n{d['text']}"
                          for i, d in enumerate(docs)) or "(no results)"
    filter_note = ""
    if filters:
        filter_note = ("Search filters applied: " + ", ".join(f"{k} = {v}" for k, v in filters.items()) +
                       ". Every item in the Context already matches these filters.\n\n")
    prompt = fill(ANSWER_USER_PROMPT, filter_note=filter_note, context=context,
                  history=format_history(history) or "(none)", query=query)
    t.info["prompt_chars"] = len(ANSWER_SYSTEM_PROMPT) + len(prompt)
    with t.step("generate"):
        answer = await gemini(prompt, system=ANSWER_SYSTEM_PROMPT)
    answer, removed = enforce_links(answer, docs)
    answer = linkify_urls(answer)
    if removed:
        t.info["links_removed"] = removed  # links the model wrote that the Context did not support
    t.info["answer_chars"] = len(answer)
    return answer
