"""search_courses: the RAG search as a Gemini tool, with a per-question call limit.

One call runs the whole pipeline inside retrieval.retrieve():
query -> dense embed (Vertex) + sparse embed (BM25) -> Qdrant hybrid search (RRF, filtered) -> top TOP_K chunks.
"""
import logging
from dataclasses import dataclass, field

from ai_search_service.core.config import MAX_SEARCHES
from ai_search_service.rag import retrieval
from ai_search_service.rag.filters import KB_CONTENT_TYPES, clean_filters

log = logging.getLogger("rag.tools")


@dataclass
class SearchState:
    """What api.py needs after the model finishes (frontend chunks, enforce_links, metadata)."""
    docs: list[dict] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)   # what the model actually searched
    filters_applied: dict = field(default_factory=dict)
    calls: int = 0                                      # searches that really ran
    limit_hit: bool = False                             # the model asked for more searches than allowed
    error: str | None = None                            # a search that raised (Qdrant / embedding down), "Type: message"


def chunk_header(payload: dict) -> str:
    """Metadata line shown before each chunk: the text itself does not say name/type/language/link."""
    fields = (("Name", payload.get("name")),
              ("Type", payload.get("contentType")), ("Language", payload.get("language")),
              ("Link", payload.get("artifactUrl")))
    return " | ".join(f"{k}: {str(v).strip()}" for k, v in fields if v and str(v).strip())


def make_search_tool(t, state: SearchState, max_searches: int = MAX_SEARCHES):
    """Build the tool for ONE request. `t` (Timings) and `state` are captured by the closure; a
    module-level function would share them between concurrent requests."""

    async def search_courses(
        query: str,
        contentType: str | None = None,    # plain str: the SDK cannot coerce Literal[...] | None arguments
    ) -> dict:
        """Search the Karmayogi Bharat knowledge base for courses and their resources.

        Call this for ANY question about courses, topics to learn, course contents or links.
        Do NOT call it for greetings, thanks, off-topic questions, or questions the conversation
        already answers. Call it at most once per message; do not search again, whatever the result.

        Args:
            query: Standalone search query. Resolve follow-ups from the conversation
                (e.g. 'and its modules?' -> 'modules of the Python course'). Never empty.
            contentType: One of {types}. Only set if the user's latest message explicitly asks for a type.
        """
        query = (query or "").strip()
        if not query:
            return {"error": "query is required"}

        # The limit. No await between the check and the increment, so parallel calls cannot both slip through.
        if state.calls >= max_searches:
            state.limit_hit = True
            return {"error": f"Search limit of {max_searches} reached. Do not call search_courses again; "
                             "answer with the results you already have."}
        state.calls += 1

        filters = clean_filters({"contentType": contentType})     # drop unknown values
        try:
            docs = await retrieval.retrieve(query, t, filters)    # looked up at call time: tests can spy on it
        except Exception as exc:
            # Qdrant or the embedding service is down. Hand the model a tool error (it writes the "problem getting
            # course information" reply, see the answer rules) and tell api.py through state.error.
            log.exception("search_courses failed for query=%r", query)
            state.error = f"{type(exc).__name__}: {exc}"
            return {"error": "The course search is temporarily unavailable."}

        state.queries.append(query)
        state.filters_applied = filters
        seen = {d["id"] for d in state.docs}                      # a second search must not duplicate chunks
        state.docs += [d for d in docs if d["id"] not in seen]

        return {
            "query": query,
            "filters_applied": filters,
            "searches_left": max_searches - state.calls,
            "results": [{"header": chunk_header(d["payload"]), "content": d["text"]} for d in docs],
            "note": None if docs else "No matching content found.",
        }

    # The SDK turns a callable into a schema WITHOUT the Literal enums, so the allowed values go in the
    # docstring the model reads. clean_filters still rejects anything outside the data.
    search_courses.__doc__ = search_courses.__doc__.format(types=", ".join(KB_CONTENT_TYPES))
    return search_courses
