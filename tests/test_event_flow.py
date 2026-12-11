"""Tests for turning a /chat response into an event, publishing it, and saving it to Postgres.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
The Postgres test needs DATABASE_URL and is skipped when the database cannot be reached.
"""
import unittest
import uuid
from unittest.mock import AsyncMock, patch

from ai_search_service.api import ChatRequest, _reply
from ai_search_service.events import producer
from ai_search_service.events.schema import event_from_response

REQ = ChatRequest(session_id="s1", conversation_id="c1", query="python courses?")


class _T:
    conversation_id = "c1"


CHUNK = {"Identifier": "do_1", "Name": "Python Basics", "Description": "Intro", "ContentType": "Course",
         "ArtifactUrl": "https://example.org/a", "mimeType": "application/pdf", "contentStart": 0,
         "ContentEnd": 480, "similarity": 0.82, "content": "the full chunk text"}


def _response(**kw) -> dict:
    return _reply(REQ, _T(), "the answer", **kw).model_dump()


class EventFromResponseTest(unittest.TestCase):
    def test_answered_turn(self):
        resp = _response(chunks=[CHUNK], search_flag=True, rewritten_query="python courses in Hindi",
                         metadata_filters=[{"field": "language", "value": "Hindi"}])
        e = event_from_response("hash123", resp)
        self.assertEqual((e.user_id, e.session_id, e.conversation_id), ("hash123", "s1", "c1"))
        self.assertEqual((e.query, e.answer, e.rewritten_query), ("python courses?", "the answer", "python courses in Hindi"))
        self.assertEqual(e.metadata_filters[0].field, "language")
        c = e.retrieved_chunks[0]
        self.assertEqual((c.identifier, c.content_type, c.artifact_url, c.mime_type, c.similarity),
                         ("do_1", "Course", "https://example.org/a", "application/pdf", 0.82))
        self.assertNotIn("content", c.model_dump())  # the chunk text is not sent

    def test_small_talk_has_no_chunks(self):
        e = event_from_response("h", _response())
        self.assertIsNone(e.retrieved_chunks)
        self.assertIsNone(e.rewritten_query)
        self.assertEqual(e.metadata_filters, [])

    def test_no_search_keeps_empty_list(self):
        self.assertEqual(event_from_response("h", _response(chunks=[])).retrieved_chunks, [])

    def test_unknown_artifact_url_becomes_null(self):
        e = event_from_response("h", _response(chunks=[{**CHUNK, "ArtifactUrl": "unknown"}]))
        self.assertIsNone(e.retrieved_chunks[0].artifact_url)


class PublishResponseTest(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_does_nothing(self):
        with patch.object(producer.settings, "kafka_enabled", False), \
                patch.object(producer, "publish", AsyncMock()) as pub:
            await producer.publish_response("h", _response())
        pub.assert_not_awaited()

    async def test_enabled_publishes_the_event(self):
        with patch.object(producer.settings, "kafka_enabled", True), \
                patch.object(producer, "publish", AsyncMock()) as pub:
            await producer.publish_response("h", _response())
        pub.assert_awaited_once()
        self.assertEqual(pub.await_args.args[0].conversation_id, "c1")

    async def test_bad_response_is_logged_not_raised(self):
        with patch.object(producer.settings, "kafka_enabled", True), \
                patch.object(producer, "publish", AsyncMock()) as pub:
            await producer.publish_response("h", {"answer": "missing the other fields"})
        pub.assert_not_awaited()


def _db_reachable() -> bool:
    try:
        from ai_search_service.storage import db
        with db.connect() as conn:
            conn.execute("select 1 from chat_history limit 1")
        return True
    except Exception:
        return False


@unittest.skipUnless(_db_reachable(), "Postgres / chat_history not reachable")
class InsertChatHistoryTest(unittest.TestCase):
    def test_insert_then_duplicate_is_ignored(self):
        from ai_search_service.storage import db
        cid = f"test-{uuid.uuid4()}"
        event = event_from_response("hash123", _response(chunks=[CHUNK], search_flag=True,
                                                         metadata_filters=[{"field": "language", "value": "Hindi"}]))
        event = event.model_copy(update={"conversation_id": cid})
        try:
            self.assertTrue(db.insert_chat_history(event))
            self.assertFalse(db.insert_chat_history(event))  # same conversation_id: ignored
            with db.connect() as conn:
                n, chunks, filters, tools = conn.execute(
                    "select count(*), max(retrieved_chunks->0->>'identifier'), max(metadata_filters->0->>'value'), "
                    "bool_and(tool_calls is null) from chat_history where conversation_id = %s", (cid,)).fetchone()
            self.assertEqual((n, chunks, filters, tools), (1, "do_1", "Hindi", True))
        finally:
            with db.connect() as conn:
                conn.execute("delete from chat_history where conversation_id = %s", (cid,))


if __name__ == "__main__":
    unittest.main()
