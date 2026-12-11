"""Producer tests: publish() sends a valid event and never raises. A fake producer is used, no Kafka needed.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest
from unittest.mock import AsyncMock, patch

from ai_search_service.events import producer
from ai_search_service.events.schema import ChatTurnEvent

EVENT = ChatTurnEvent(user_id="u", session_id="s-1", conversation_id="c-1", query="q", answer="a",
                      metadata_filters=[{"field": "language", "value": "Hindi"}])


class PublishTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.fake = AsyncMock()
        patcher = patch.object(producer, "_producer", self.fake)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_sends_json_to_the_topic_keyed_by_session(self):
        with patch.object(producer.settings, "kafka_enabled", True):
            await producer.publish(EVENT)
        self.fake.send_and_wait.assert_awaited_once()
        (topic,), kwargs = self.fake.send_and_wait.await_args
        self.assertEqual(topic, producer.settings.kafka_topic)
        self.assertEqual(kwargs["key"], b"s-1")
        self.assertEqual(ChatTurnEvent.model_validate_json(kwargs["value"]), EVENT)  # what the consumer will read

    async def test_does_nothing_when_disabled(self):
        with patch.object(producer.settings, "kafka_enabled", False):
            await producer.publish(EVENT)
        self.fake.send_and_wait.assert_not_awaited()

    async def test_kafka_error_is_logged_not_raised(self):
        self.fake.send_and_wait.side_effect = RuntimeError("broker down")
        with patch.object(producer.settings, "kafka_enabled", True), self.assertLogs("rag.events", "ERROR"):
            await producer.publish(EVENT)  # must not raise

    async def test_not_started_is_logged_not_raised(self):
        with patch.object(producer, "_producer", None), patch.object(producer.settings, "kafka_enabled", True), \
                self.assertLogs("rag.events", "WARNING"):
            await producer.publish(EVENT)


if __name__ == "__main__":
    unittest.main()
