"""asks_for_name: the user's name is put in the LLM prompt only for an explicit request.

Run from the project root: python -m unittest tests.test_name_request   (pytest also works)
"""
import unittest

from ai_search_service.rag.detection.name_request import asks_for_name


class NameRequestTest(unittest.TestCase):
    def test_explicit_requests_match(self):
        for text in ("what is my name", "What's my name?", "tell me my full name", "my first name please",
                     "Who am I?", "mera naam kya hai", "meri naam", "mera poora naam"):
            with self.subTest(text):
                self.assertTrue(asks_for_name(text))

    def test_other_questions_do_not_match(self):
        for text in ("what is my designation", "tell me my details", "suggest courses for my department",
                     "what is the name of the course", "my username is not working", "which ministry am I in",
                     "courses on cyber security"):
            with self.subTest(text):
                self.assertFalse(asks_for_name(text))


if __name__ == "__main__":
    unittest.main()
