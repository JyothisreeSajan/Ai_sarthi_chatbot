"""Redis cache of the user profile (the few fields the LLM may use). Keys use the HMAC user hash, never the raw id.

user:{user_hash}:profile       -> STRING  JSON of the allowlisted fields; TTL PROFILE_TTL
user:{user_hash}:profile_fail  -> STRING  "1" after a failed fetch; TTL PROFILE_FAIL_TTL (so a down API is not called on every message)
"""
import json

from ai_search_service.core.config import PROFILE_FAIL_TTL, PROFILE_TTL
from ai_search_service.storage.session_store import rds


def _profile_key(user_hash: str) -> str:
    return f"user:{user_hash}:profile"


def _fail_key(user_hash: str) -> str:
    return f"user:{user_hash}:profile_fail"


async def get_profile(user_hash: str) -> dict | None:
    """The cached profile, or None when absent. An empty dict means 'fetched, but nothing usable in it'."""
    raw = await rds.get(_profile_key(user_hash))
    return json.loads(raw) if raw is not None else None


async def save_profile(user_hash: str, profile: dict) -> None:
    await rds.set(_profile_key(user_hash), json.dumps(profile), ex=PROFILE_TTL)
    await rds.delete(_fail_key(user_hash))


async def mark_failed(user_hash: str) -> None:
    await rds.set(_fail_key(user_hash), "1", ex=PROFILE_FAIL_TTL)


async def recently_failed(user_hash: str) -> bool:
    return bool(await rds.exists(_fail_key(user_hash)))
