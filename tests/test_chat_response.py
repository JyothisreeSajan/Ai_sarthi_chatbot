"""ChatResponse tests: retrieved chunks must reach the response, and unknown fields must be rejected.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest

from pydantic import ValidationError

from ai_search_service.api import ChatRequest, _reply

REQ = ChatRequest(session_id="s1", conversation_id="c1", query="hello")


class _T:
    conversation_id = "c1"


class ChatResponseTest(unittest.TestCase):
    def test_chunks_are_returned(self):
        chunks = [{"Identifier": "do_1", "similarity": 0.9}]
        resp = _reply(REQ, _T(), "answer", chunks, search_flag=True)
        self.assertEqual(resp.retrieved_chunks, chunks)
        self.assertEqual(resp.model_dump()["retrieved_chunks"], chunks)

    def test_empty_chunks_stay_empty_list(self):
        self.assertEqual(_reply(REQ, _T(), "answer", []).retrieved_chunks, [])

    def test_unknown_field_is_rejected(self):
        from ai_search_service.api import ChatResponse
        with self.assertRaises(ValidationError):
            ChatResponse(session_id="s", conversation_id="c", query="q", answer="a", RetrievedChunks=[])


if __name__ == "__main__":
    unittest.main()
