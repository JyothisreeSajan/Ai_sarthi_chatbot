"""Tests for rag/links.py: removing unsupported links from the answer and rendering the rest.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest

from ai_search_service.rag.links import enforce_links, linkify_urls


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


if __name__ == "__main__":
    unittest.main()
