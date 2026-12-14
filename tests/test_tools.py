"""Tests for rag/tools.py: the chunk header and the search_courses tool (retrieval is patched out).

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from ai_search_service.rag import retrieval
from ai_search_service.rag.tools import SearchState, chunk_header, make_search_tool


class ChunkHeaderTest(unittest.TestCase):
    def test_link_is_added_exactly(self):
        url = "https://portal.igotkarmayogi.gov.in/content-store/content/do_1/artifact/do_1_x.pdf"
        header = chunk_header({"name": "Study Material", "contentType": "Resource", "artifactUrl": url})
        self.assertTrue(header.endswith(f"Link: {url}"))

    def test_empty_link_is_left_out(self):
        self.assertNotIn("Link", chunk_header({"name": "Cyber", "contentType": "Course", "artifactUrl": ""}))
        self.assertNotIn("Link", chunk_header({"name": "Cyber", "contentType": "Course"}))


class SearchToolTest(unittest.TestCase):
    DOC = {"id": "1", "text": "body", "score": 1.0,
           "payload": {"name": "Cyber", "contentType": "Course", "artifactUrl": "https://p.org/a"}}

    def _call(self, tool, **kwargs):
        return asyncio.run(tool(**kwargs))

    def test_content_type_is_cleaned_and_passed_to_retrieve(self):
        state, retrieve = SearchState(), AsyncMock(return_value=[self.DOC])
        with patch.object(retrieval, "retrieve", retrieve):
            out = self._call(make_search_tool(object(), state), query=" cyber ", contentType="course")
        query, _t, filters = retrieve.call_args.args
        self.assertEqual((query, filters), ("cyber", {"contentType": "Course"}))
        self.assertEqual(state.filters_applied, {"contentType": "Course"})
        self.assertEqual(out["results"][0]["header"], "Name: Cyber | Type: Course | Link: https://p.org/a")
        self.assertEqual((state.calls, state.queries, len(state.docs)), (1, ["cyber"], 1))

    def test_unknown_content_type_is_dropped(self):
        retrieve = AsyncMock(return_value=[])
        with patch.object(retrieval, "retrieve", retrieve):
            out = self._call(make_search_tool(object(), SearchState()), query="q", contentType="Video")
        self.assertEqual(retrieve.call_args.args[2], {})
        self.assertEqual(out["note"], "No matching content found.")

    def test_empty_query_is_an_error_and_does_not_search(self):
        retrieve = AsyncMock()
        with patch.object(retrieval, "retrieve", retrieve):
            state = SearchState()
            out = self._call(make_search_tool(object(), state), query="  ")
        self.assertEqual(out, {"error": "query is required"})
        retrieve.assert_not_called()
        self.assertEqual(state.calls, 0)

    def test_retrieve_failure_becomes_a_tool_error(self):
        state = SearchState()
        retrieve = AsyncMock(side_effect=ConnectionError("qdrant down"))
        with patch.object(retrieval, "retrieve", retrieve):
            out = self._call(make_search_tool(object(), state), query="procurement")
        self.assertIn("error", out)
        self.assertNotIn("qdrant", out["error"])             # internals are not shown to the model
        self.assertEqual(state.error, "ConnectionError: qdrant down")
        self.assertEqual((state.queries, state.docs), ([], []))

    def test_search_limit(self):
        state, retrieve = SearchState(), AsyncMock(return_value=[self.DOC])
        with patch.object(retrieval, "retrieve", retrieve):
            tool = make_search_tool(object(), state, max_searches=1)
            self._call(tool, query="a")
            out = self._call(tool, query="b")
        self.assertIn("Search limit", out["error"])
        self.assertTrue(state.limit_hit)
        self.assertEqual((state.calls, retrieve.await_count), (1, 1))

    def test_tool_description_lists_content_types_only(self):
        doc = make_search_tool(object(), SearchState()).__doc__
        self.assertIn("Course, Resource", doc)
        self.assertNotIn("language", doc)


if __name__ == "__main__":
    unittest.main()
