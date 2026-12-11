"""Kafka consumer: reads chat turn events and writes them to Postgres (chat_history).

Run (separate from the API):  python -m ai_search_service.consumer.main

- An invalid message is logged and skipped, so one bad message cannot block the rest.
- A Postgres error is retried until it works; the Kafka offset is committed only after the row is saved,
  so nothing is lost. A message delivered twice is ignored by the table's primary key.
"""
import asyncio
import logging

from aiokafka import AIOKafkaConsumer
from pydantic import ValidationError

from ai_search_service.core.config import settings
from ai_search_service.events.schema import ChatTurnEvent
from ai_search_service.storage import db

GROUP_ID = "chat-history-writer"
RETRY_SECONDS = 5

log = logging.getLogger("rag.consumer")


async def handle(msg) -> None:
    where = f"partition={msg.partition} offset={msg.offset}"
    log.info("received message %s key=%s bytes=%s", where, msg.key.decode() if msg.key else None, len(msg.value))
    try:
        event = ChatTurnEvent.model_validate_json(msg.value)
    except ValidationError:
        log.exception("invalid chat turn event SKIPPED %s: %.200s", where, msg.value)
        return
    log.info("valid event %s conversation_id=%s session_id=%s schema_version=%s",
             where, event.conversation_id, event.session_id, event.schema_version)
    attempt = 0
    while True:
        attempt += 1
        try:
            inserted = await asyncio.to_thread(db.insert_chat_history, event)
            log.info("%s conversation_id=%s", "saved to postgres" if inserted else "duplicate ignored",
                     event.conversation_id)
            return
        except Exception:
            log.exception("postgres write FAILED (attempt %s), retrying in %ss conversation_id=%s", attempt,
                          RETRY_SECONDS, event.conversation_id)
            await asyncio.sleep(RETRY_SECONDS)


async def run() -> None:
    consumer = AIOKafkaConsumer(
        settings.kafka_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id=GROUP_ID,
        enable_auto_commit=False,        # committed by hand, after the row is saved
        auto_offset_reset="earliest",    # a new group starts from the oldest event
    )
    await consumer.start()
    log.info("consumer started: servers=%s topic=%s group=%s",
             settings.kafka_bootstrap_servers, settings.kafka_topic, GROUP_ID)
    try:
        async for msg in consumer:
            await handle(msg)
            await consumer.commit()
            log.info("offset committed partition=%s next_offset=%s", msg.partition, msg.offset + 1)
    finally:
        await consumer.stop()
        log.info("consumer stopped")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
