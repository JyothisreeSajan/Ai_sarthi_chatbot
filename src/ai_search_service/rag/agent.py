"""One Gemini call with the search_courses tool.

The model reads the conversation, decides whether to call search_courses, and writes the answer from what the
tool returns. The decisions are made by the model following AGENT_SYSTEM_PROMPT; this module only runs the call.
"""
import json
import logging
import re

from fastapi import HTTPException
from google.genai import types

from ai_search_service.core.config import GEMINI_MODEL, LLM_RETRIES, MAX_SEARCHES
from ai_search_service.rag.detection.name_request import asks_for_name
from ai_search_service.rag.genai_client import genai_client
from ai_search_service.rag.links import enforce_links, linkify_urls
from ai_search_service.rag.prompts import AGENT_SYSTEM_PROMPT, AGENT_USER_PROMPT, fill, format_profile
from ai_search_service.rag.tools import SearchState, make_search_tool
from ai_search_service.storage.session_store import format_history

log = logging.getLogger("rag.timing")

# Last-resort message, only when the SDK stops at its call cap without any text. Normally the model writes the
# no-result / tool-error reply itself (rule 3 of the answer rules).
NO_ANSWER = "I'm sorry, I couldn't fetch the information right now. Please try again later."


def parse_reply(text: str) -> tuple[str, bool]:
    """The model's final reply is {"answer": ..., "search_flag": ...}. Returns (answer, search_flag).
    If it is not valid JSON (the model ignored the format), the whole text is the answer and the flag is False."""
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())   # tolerate a code fence
    try:
        data = json.loads(raw)
        answer = data["answer"]
        if not isinstance(answer, str):
            raise TypeError("answer is not a string")
        return answer.strip(), data.get("search_flag") is True
    except (ValueError, KeyError, TypeError):
        log.warning("agent reply was not the expected JSON; using the raw text, search_flag=False")
        return text.strip(), False


def _contents(history: list[dict], query: str, profile: dict | None = None) -> list[types.Content]:
    """ONE user turn built from AGENT_USER_PROMPT: the last Q&A turns (Redis, "(none)" for a new session)
    + the user's profile (Redis, "(not available)" when there is none) + the latest message. The model reads
    both from this text, not from separate chat turns or a tool. The name is only included when the message asks for it."""
    prompt = fill(AGENT_USER_PROMPT, history=format_history(history) or "(none)",
                  profile=format_profile(profile, include_name=asks_for_name(query)), query=query)
    return [types.Content(role="user", parts=[types.Part(text=prompt)])]


async def run_agent(history: list[dict], query: str, t, profile: dict | None = None) -> tuple[str, SearchState]:
    """Returns the final answer and the SearchState (docs, queries, filters, call count) of this request."""
    last: Exception | None = None
    for attempt in range(1, LLM_RETRIES + 2):
        state = SearchState()  # fresh per attempt, so a retry never mixes in a failed attempt's searches
        config = types.GenerateContentConfig(
            system_instruction=AGENT_SYSTEM_PROMPT, temperature=0.0,
            tools=[make_search_tool(t, state)],
            # Safety net behind the limit inside the tool. The SDK counts model round trips and does NOT
            # run the tools of the last one, so: MAX_SEARCHES rounds that search, one round in which the tool
            # answers "limit reached", and one final round in which the model writes its answer.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=MAX_SEARCHES + 2))
        try:
            resp = await genai_client.aio.models.generate_content(
                model=GEMINI_MODEL, contents=_contents(history, query, profile), config=config)
            break
        except Exception as exc:
            last = exc
            log.warning("agent attempt %d/%d failed: %r", attempt, LLM_RETRIES + 1, exc)
    else:
        raise HTTPException(status_code=500, detail="Internal error: could not process the question.") from last

    answer, state.search_flag = parse_reply(resp.text or "")
    if not answer:  # the SDK stopped on an unanswered tool call (call cap reached)
        t.info["empty_answer"] = True
        answer = NO_ANSWER
    if state.docs:
        answer, removed = enforce_links(answer, state.docs)  # drop links the results do not support
        answer = linkify_urls(answer)
        if removed:
            t.info["links_removed"] = removed  # links the model wrote that the results did not support
    t.info["answer_chars"] = len(answer)
    return answer, state
