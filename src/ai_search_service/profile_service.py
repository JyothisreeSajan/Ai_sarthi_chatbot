"""Get the user's profile: Redis first, otherwise call the user API once (shared by concurrent callers).

ensure() never raises and only does a Redis lookup. It returns the cached profile, a fetch that is running
(asyncio.Task), or None. wait() turns that into a profile, waiting at most PROFILE_TIMEOUT seconds.
Used by POST /profile/warm (frontend, when the chat opens) and, later, by /chat.
"""
import asyncio
import logging

from ai_search_service.clients import user_api
from ai_search_service.core.auth import AuthenticatedUser
from ai_search_service.core.config import PROFILE_TIMEOUT, settings
from ai_search_service.storage import profile_store

log = logging.getLogger("rag.profile")

# user_hash -> the fetch running now. One per user, so two quick requests (or two tabs) make ONE API call.
# With several server workers each worker has its own map: at worst one extra, harmless call per worker.
_inflight: dict[str, asyncio.Task] = {}


async def _fetch_and_store(user_id: str, user_hash: str) -> dict | None:
    """Runs as a background task: call the API, cache the result. Never raises."""
    try:
        profile = await user_api.fetch_profile(user_id)
    except user_api.ProfileFetchError as exc:
        log.warning("profile fetch failed: %s", exc)  # the message is the error type only, never the id or data
        await _mark_failed(user_hash)
        return None
    except Exception:
        log.exception("profile fetch crashed")
        return None
    try:
        await profile_store.save_profile(user_hash, profile)
    except Exception:  # Redis down: the caller still gets the profile for this request
        log.exception("profile could not be cached")
    return profile


async def _mark_failed(user_hash: str) -> None:
    try:
        await profile_store.mark_failed(user_hash)
    except Exception:
        log.exception("profile failure marker could not be saved")


async def ensure(user: AuthenticatedUser) -> dict | asyncio.Task | None:
    """Cached profile (dict), a fetch in progress (Task), or None (feature off, failed recently, Redis down)."""
    if not settings.user_profile_enabled:
        return None
    try:
        if (cached := await profile_store.get_profile(user.user_hash)) is not None:
            return cached
        if await profile_store.recently_failed(user.user_hash):
            return None
    except Exception:  # Redis down: the chat must still work, just without the profile
        log.exception("profile cache lookup failed")
        return None
    # No await between this check and the assignment below, so two callers can never both start a fetch.
    task = _inflight.get(user.user_hash)
    if task is None:
        task = asyncio.create_task(_fetch_and_store(user.user_id, user.user_hash))
        _inflight[user.user_hash] = task  # also keeps a reference, so the task is not garbage-collected
        task.add_done_callback(lambda _: _inflight.pop(user.user_hash, None))
    return task


async def wait(pending: dict | asyncio.Task | None, timeout: float = PROFILE_TIMEOUT) -> dict | None:
    """The profile, waiting at most `timeout` seconds for a running fetch.
    On timeout returns None; the fetch keeps running and still fills the cache."""
    if isinstance(pending, asyncio.Task):
        try:
            return await asyncio.wait_for(asyncio.shield(pending), timeout)  # shield: a timeout must not cancel the fetch
        except asyncio.TimeoutError:
            return None
    return pending
