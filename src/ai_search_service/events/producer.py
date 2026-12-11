"""Kafka producer for chat turn events. The only module that sends to Kafka.

One producer is started with the app (start_producer) and closed with it (stop_producer). publish()
never raises: a Kafka problem is logged and the user's answer is never affected.

With KAFKA_ENABLED=false (the default) every function here does nothing.
"""
import logging
import time

from aiokafka import AIOKafkaProducer

from ai_search_service.core.config import settings
from ai_search_service.events.schema import ChatTurnEvent, event_from_response

log = logging.getLogger("rag.events")

_producer: AIOKafkaProducer | None = None


async def start_producer() -> None:
    """Connect to Kafka at app start. If Kafka is down the app still starts; events are then skipped
    (and logged) instead of failing every chat request."""
    global _producer
    if not settings.kafka_enabled:
        return
    producer = AIOKafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        acks="all",                # wait until the broker has the message
        enable_idempotence=True,   # a retry never creates a duplicate
    )
    try:
        await producer.start()
    except Exception:
        log.exception("kafka producer could not start (%s); chat turn events will NOT be published",
                      settings.kafka_bootstrap_servers)
        await producer.stop()
        return
    _producer = producer
    log.info("kafka producer started: servers=%s topic=%s", settings.kafka_bootstrap_servers, settings.kafka_topic)


async def stop_producer() -> None:
    global _producer
    if _producer is not None:
        await _producer.stop()  # flushes anything still waiting to be sent
        _producer = None
        log.info("kafka producer stopped")


async def publish(event: ChatTurnEvent) -> None:
    """Send one event. Keyed by session_id, so one session's events stay in order."""
    if not settings.kafka_enabled:
        return
    if _producer is None:
        log.warning("kafka producer is not running; event NOT published conversation_id=%s", event.conversation_id)
        return
    value = event.model_dump_json().encode()
    start = time.perf_counter()
    try:
        meta = await _producer.send_and_wait(settings.kafka_topic, value=value, key=event.session_id.encode())
    except Exception:
        log.exception("kafka publish FAILED topic=%s conversation_id=%s session_id=%s",
                      settings.kafka_topic, event.conversation_id, event.session_id)
        return
    # no query / answer text in the log, only ids and sizes
    log.info("kafka publish ok topic=%s partition=%s offset=%s conversation_id=%s session_id=%s "
             "chunks=%s filters=%s follow_up=%s bytes=%s ms=%.1f",
             meta.topic, meta.partition, meta.offset, event.conversation_id, event.session_id,
             "none" if event.retrieved_chunks is None else len(event.retrieved_chunks),
             len(event.metadata_filters), event.rewritten_query is not None, len(value),
             (time.perf_counter() - start) * 1000)


async def publish_response(user_id: str, response: dict) -> None:
    """Build the event from a /chat response (dict) and send it. Never raises."""
    if not settings.kafka_enabled:
        return
    try:
        event = event_from_response(user_id, response)
    except Exception:
        log.exception("could not build chat turn event conversation_id=%s", response.get("conversation_id"))
        return
    await publish(event)
