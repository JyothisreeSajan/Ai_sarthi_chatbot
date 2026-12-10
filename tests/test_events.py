"""ChatTurnEvent tests: the Kafka event contract.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import json
import unittest
from datetime import timedelta

from pydantic import ValidationError

from ai_search_service.events.schema import EVENT_SCHEMA_VERSION, ChatTurnEvent

# a full event, as it would be published for an answered follow-up question
SAMPLE = {
    "user_id": "9f2c1e7a" * 8,
    "session_id": "s-123",
    "conversation_id": "c-456",
    "query": "and in Hindi?",
    "answer": "Here are the courses...",
    "rewritten_query": "Python courses in Hindi",
    "metadata_filters": [{"field": "language", "value": "Hindi"}],
    "retrieved_chunks": [{
        "identifier": "do_1", "name": "Python Basics", "description": "Intro", "content_type": "Course",
        "artifact_url": "https://example.org/a", "mime_type": "application/pdf",
        "content_start": 0, "content_end": 480, "similarity": 0.82,
    }],
}


class ChatTurnEventTest(unittest.TestCase):
    def test_full_event_round_trips_through_json(self):
        event = ChatTurnEvent(**SAMPLE)
        again = ChatTurnEvent.model_validate_json(event.model_dump_json())
        self.assertEqual(again, event)
        self.assertEqual(json.loads(event.model_dump_json())["retrieved_chunks"][0]["similarity"], 0.82)

    def test_defaults_for_a_turn_without_search(self):
        event = ChatTurnEvent(user_id="u", session_id="s", conversation_id="c", query="hi", answer="hello")
        self.assertEqual(event.schema_version, EVENT_SCHEMA_VERSION)
        self.assertIsNone(event.rewritten_query)
        self.assertEqual(event.metadata_filters, [])
        self.assertIsNone(event.retrieved_chunks)

    def test_placeholders_default_to_null_and_stay_in_the_json(self):
        data = json.loads(ChatTurnEvent(**SAMPLE).model_dump_json())
        self.assertIn("tool_calls", data)
        self.assertIn("semantic_cache_hit", data)
        self.assertIsNone(data["tool_calls"])
        self.assertIsNone(data["semantic_cache_hit"])

    def test_created_at_is_utc(self):
        self.assertEqual(ChatTurnEvent(**SAMPLE).created_at.utcoffset(), timedelta(0))

    def test_required_fields(self):
        for missing in ("user_id", "session_id", "conversation_id", "query", "answer"):
            data = {k: v for k, v in SAMPLE.items() if k != missing}
            with self.assertRaises(ValidationError, msg=missing):
                ChatTurnEvent(**data)

    def test_unknown_field_is_rejected(self):
        with self.assertRaises(ValidationError):
            ChatTurnEvent(**SAMPLE, user_hash="x")


if __name__ == "__main__":
    unittest.main()
