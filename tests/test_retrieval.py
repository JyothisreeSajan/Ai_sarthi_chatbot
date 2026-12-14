"""Tests for rag/retrieval.py: the filter is sent to Qdrant inside each Prefetch; contentType is never dropped.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
No Qdrant or LLM calls are made: they are patched out.
"""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from ai_search_service.rag import retrieval


class _Timings:
    def __init__(self):
        self.info = {}

    def step(self, _name):
        from contextlib import nullcontext
        return nullcontext()


def _run_retrieve(filters, results):
    """Run retrieve() with Qdrant returning `results`; return (docs, filters used per call, t)."""
    calls = []

    async def fake_query_points(**kwargs):
        qfilter = kwargs["prefetch"][0].filter
        calls.append(sorted(c.key for c in qfilter.must) if qfilter else [])
        return SimpleNamespace(points=[
            SimpleNamespace(id=d["id"], payload={"content": d["text"]}, score=d["score"])
            for d in results[len(calls) - 1]])

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
        embed_content=AsyncMock(return_value=SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0])])))))
    fake_sparse = SimpleNamespace(query_embed=lambda _q: iter(
        [SimpleNamespace(indices=np.array([1]), values=np.array([1.0]))]))

    t = _Timings()
    with patch.object(retrieval, "genai_client", fake_client), \
            patch.object(retrieval, "sparse_model", fake_sparse, create=True), \
            patch.object(retrieval.qdrant, "query_points", fake_query_points):
        docs = asyncio.run(retrieval.retrieve("q", t, filters))
    return docs, calls, t


class RetrieveTest(unittest.TestCase):
    DOC = {"id": "1", "text": "t", "payload": {}, "score": 1.0}

    def test_course_filter_with_no_match_returns_nothing_and_does_not_retry(self):
        docs, calls, t = _run_retrieve({"contentType": "Course"}, [[]])
        self.assertEqual(docs, [])
        self.assertEqual(calls, [["contentType"]])
        self.assertEqual(t.info["docs_fetched"], 0)

    def test_match_is_returned_with_the_filter_in_the_query(self):
        docs, calls, t = _run_retrieve({"contentType": "Course"}, [[self.DOC]])
        self.assertEqual([d["id"] for d in docs], ["1"])
        self.assertEqual(calls, [["contentType"]])

    def test_no_filters_sends_no_filter(self):
        docs, calls, t = _run_retrieve(None, [[self.DOC]])
        self.assertEqual(calls, [[]])


if __name__ == "__main__":
    unittest.main()
