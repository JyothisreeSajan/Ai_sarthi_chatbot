"""Metadata filter tests: validation of the LLM's filters, the link in the chunk header, and the
retrieval fallback (language is dropped when nothing matches, contentType never is).

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
No Qdrant or LLM calls are made: they are patched out.
"""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from ai_search_service.rag import retrieval
from ai_search_service.api import _filters_to_list
from ai_search_service.rag.llm import _clean_filters, chunk_header, enforce_links, linkify_urls
from ai_search_service.rag.prompts import (ANSWER_SYSTEM_PROMPT, ANSWER_USER_PROMPT, FOLLOWUP_SYSTEM_PROMPT,
                                           FOLLOWUP_USER_PROMPT, SEARCH_SYSTEM_PROMPT, SEARCH_USER_PROMPT,
                                           SYSTEM_COMMON, fill)


class FiltersToListTest(unittest.TestCase):
    def test_dict_becomes_list_of_objects(self):
        self.assertEqual(_filters_to_list({"language": "Hindi", "contentType": "Course"}),
                         [{"field": "language", "value": "Hindi"},
                          {"field": "contentType", "value": "Course"}])

    def test_empty(self):
        self.assertEqual(_filters_to_list({}), [])


class CleanFiltersTest(unittest.TestCase):
    def test_valid_values_are_normalised(self):
        self.assertEqual(_clean_filters({"language": " hindi ", "contentType": "course"}),
                         {"language": "Hindi", "contentType": "Course"})

    def test_resource_is_accepted(self):
        self.assertEqual(_clean_filters({"contentType": "Resource"}), {"contentType": "Resource"})

    def test_unknown_or_empty_values_are_dropped(self):
        self.assertEqual(_clean_filters({"language": "French", "contentType": "Video"}), {})
        self.assertEqual(_clean_filters({"language": None, "contentType": None}), {})
        self.assertEqual(_clean_filters({"contentType": 5}), {})

    def test_non_dict_is_ignored(self):
        self.assertEqual(_clean_filters(None), {})
        self.assertEqual(_clean_filters("Course"), {})


class ChunkHeaderTest(unittest.TestCase):
    def test_link_is_added_exactly(self):
        url = "https://portal.igotkarmayogi.gov.in/content-store/content/do_1/artifact/do_1_x.pdf"
        header = chunk_header({"name": "Study Material", "contentType": "Resource", "artifactUrl": url})
        self.assertTrue(header.endswith(f"Link: {url}"))

    def test_empty_link_is_left_out(self):
        self.assertNotIn("Link", chunk_header({"name": "Cyber", "contentType": "Course", "artifactUrl": ""}))
        self.assertNotIn("Link", chunk_header({"name": "Cyber", "contentType": "Course"}))


class EnforceLinksTest(unittest.TestCase):
    DOCS = [{"payload": {"name": "Stay Safe in Cyber Space", "artifactUrl": ""}},
            {"payload": {"name": "Cyber Fraud Awareness", "artifactUrl": "https://example.org/courses/cfa"}}]

    def test_correct_link_is_kept(self):
        answer = "* [Cyber Fraud Awareness](https://example.org/courses/cfa)"
        self.assertEqual(enforce_links(answer, self.DOCS), (answer, 0))

    def test_invented_link_for_item_without_link_is_removed(self):
        answer = "* [Stay Safe in Cyber Space](https://example.org/courses/sscs)"
        self.assertEqual(enforce_links(answer, self.DOCS), ("* Stay Safe in Cyber Space", 1))

    def test_another_items_link_is_removed(self):
        answer = "* [Stay Safe in Cyber Space](https://example.org/courses/cfa)"
        self.assertEqual(enforce_links(answer, self.DOCS), ("* Stay Safe in Cyber Space", 1))

    def test_link_with_unknown_text_is_kept_only_if_in_context(self):
        self.assertEqual(enforce_links("[Watch](https://example.org/courses/cfa)", self.DOCS)[1], 0)
        self.assertEqual(enforce_links("[Watch](https://x.org/a)", self.DOCS), ("Watch", 1))

    def test_bare_urls(self):
        answer = "see https://x.org/a and https://example.org/courses/cfa."
        self.assertEqual(enforce_links(answer, self.DOCS), ("see  and https://example.org/courses/cfa.", 1))

    def test_no_docs_removes_every_link(self):
        self.assertEqual(enforce_links("[A](https://x.org/a)", []), ("A", 1))


class LinkifyUrlsTest(unittest.TestCase):
    def test_bare_url_under_name_becomes_open_course_link(self):
        self.assertEqual(linkify_urls("* Cyber Security\n  https://p.org/toc/do_1\n* Other"),
                         "* Cyber Security\n  [Open course](https://p.org/toc/do_1)\n* Other")

    def test_markdown_link_is_left_alone(self):
        text = "* [Cyber](https://p.org/toc/do_1)"
        self.assertEqual(linkify_urls(text), text)

    def test_trailing_punctuation_stays_outside_the_link(self):
        self.assertEqual(linkify_urls("see https://p.org/a."), "see [Open course](https://p.org/a).")

    def test_no_urls_unchanged(self):
        self.assertEqual(linkify_urls("No courses found."), "No courses found.")


class PromptTest(unittest.TestCase):
    def test_decision_prompts_ask_for_content_type(self):
        for system in (SEARCH_SYSTEM_PROMPT, FOLLOWUP_SYSTEM_PROMPT):
            self.assertIn('"contentType"', system)

    def test_every_system_prompt_starts_with_the_common_text(self):
        for system in (SEARCH_SYSTEM_PROMPT, FOLLOWUP_SYSTEM_PROMPT, ANSWER_SYSTEM_PROMPT):
            self.assertTrue(system.startswith(SYSTEM_COMMON))

    def test_system_prompts_are_static_and_user_prompts_are_filled(self):
        for system in (SEARCH_SYSTEM_PROMPT, FOLLOWUP_SYSTEM_PROMPT, ANSWER_SYSTEM_PROMPT):
            self.assertNotRegex(system, r"\{(history|query|filter_note|context)\}")
        values = dict(history="H", query="Q {context}", filter_note="", context="C")
        for template in (SEARCH_USER_PROMPT, FOLLOWUP_USER_PROMPT, ANSWER_USER_PROMPT):
            text = fill(template, **values)
            self.assertIn("Q {context}", text)  # a placeholder inside a value is left alone
            self.assertNotRegex(text.replace("Q {context}", ""), r"\{(history|query|filter_note|context)\}")


class _Timings:
    def __init__(self):
        self.info = {}

    def step(self, _name):
        from contextlib import nullcontext
        return nullcontext()


def _run_retrieve(filters, results):
    """Run retrieve() with _hybrid_search returning `results` in turn; return (docs, filters used per call, t)."""
    calls = []

    async def fake_search(_dense, _sparse, qfilter):
        calls.append(sorted(c.key for c in qfilter.must) if qfilter else [])
        return results[len(calls) - 1]

    t = _Timings()
    with patch.object(retrieval, "dense_embed", AsyncMock(return_value=[0.0])), \
            patch.object(retrieval, "sparse_embed", return_value=None), \
            patch.object(retrieval, "_hybrid_search", fake_search):
        docs = asyncio.run(retrieval.retrieve("q", t, filters))
    return docs, calls, t


class RetrieveFallbackTest(unittest.TestCase):
    DOC = {"id": "1", "text": "t", "payload": {}, "score": 1.0}

    def test_course_filter_with_no_match_returns_nothing_and_does_not_retry(self):
        docs, calls, t = _run_retrieve({"contentType": "Course"}, [[]])
        self.assertEqual(docs, [])
        self.assertEqual(calls, [["contentType"]])
        self.assertEqual(t.info["filters_applied"], {"contentType": "Course"})

    def test_language_only_filter_retries_without_filters(self):
        docs, calls, t = _run_retrieve({"language": "Hindi"}, [[], [self.DOC]])
        self.assertEqual(len(docs), 1)
        self.assertEqual(calls, [["language"], []])
        self.assertEqual(t.info["filters_applied"], {})

    def test_both_filters_drop_only_language(self):
        docs, calls, t = _run_retrieve({"language": "Hindi", "contentType": "Course"}, [[], [self.DOC]])
        self.assertEqual(len(docs), 1)
        self.assertEqual(calls, [["contentType", "language"], ["contentType"]])
        self.assertEqual(t.info["filters_applied"], {"contentType": "Course"})

    def test_match_needs_no_retry(self):
        docs, calls, t = _run_retrieve({"language": "Hindi", "contentType": "Course"}, [[self.DOC]])
        self.assertEqual(len(calls), 1)
        self.assertEqual(t.info["filters_applied"], {"language": "Hindi", "contentType": "Course"})


if __name__ == "__main__":
    unittest.main()
