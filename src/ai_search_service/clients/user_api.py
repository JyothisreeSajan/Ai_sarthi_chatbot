"""iGOT private user-read API -> the few profile fields the chatbot may use.

Server-to-server: authenticated with USER_API_KEY, not the user's token. The raw user id goes in the URL, so
callers pass AuthenticatedUser.user_id (from the verified token) and nothing else. The response also holds phone,
email, DOB, category, ...: only the paths in PROFILE_PATHS are ever read, kept or logged.
"""
import logging
import time
from typing import Any
from urllib.parse import quote

import httpx

from ai_search_service.core.config import PROFILE_TIMEOUT, settings

log = logging.getLogger("rag.profile")
# httpx logs every request URL at INFO, and our URL holds the raw user id, which must never reach the logs.
logging.getLogger("httpx").setLevel(logging.WARNING)

MAX_FIELD_CHARS = 80
_client: httpx.AsyncClient | None = None

# Profile field -> path inside result.response. One path per field, no fallbacks.
# professionalDetails is a list: the first entry is used.
PROFILE_PATHS: dict[str, tuple[str | int, ...]] = {
    "firstName": ("firstName",),
    "departmentName": ("profileDetails", "employmentDetails", "departmentName"),
    "designation": ("profileDetails", "professionalDetails", 0, "designation"),
    "orgName": ("rootOrg", "orgName"),
    "ministryOrStateOrgName": ("profileDetails", "ministryOrStateOrgName"),
    "ministryOrStateName": ("rootOrg", "ministryOrStateName"),
    "sbOrgType": ("rootOrg", "sbOrgType"),
    "sbOrgSubType": ("rootOrg", "sbOrgSubType"),
}


class ProfileFetchError(Exception):
    """The user API failed (disabled, network, timeout, non-200, bad body). The message is the error type only."""


def _get_client() -> httpx.AsyncClient:
    """One shared client: keeps the TLS connection alive, so later fetches skip the handshake."""
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=PROFILE_TIMEOUT)
    return _client


async def close() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _dig(data: Any, path: tuple[str | int, ...]) -> Any:
    """data['a'][0]['b'], or None when any step is missing."""
    for key in path:
        try:
            data = data[key]
        except (KeyError, IndexError, TypeError):
            return None
    return data


def _clean(value: Any) -> str | None:
    """One line, trimmed, length-capped, no < or > (so a value cannot close the <<< >>> block it is placed in):
    these values are user-editable text that will reach the LLM prompt."""
    if not isinstance(value, str):
        return None
    return " ".join(value.replace("<", " ").replace(">", " ").split())[:MAX_FIELD_CHARS] or None


def extract_profile(response: dict) -> dict:
    """The allowlisted fields of result.response; fields that are missing or empty are left out."""
    cleaned = {name: _clean(_dig(response, path)) for name, path in PROFILE_PATHS.items()}
    return {name: value for name, value in cleaned.items() if value}


async def fetch_profile(user_id: str) -> dict:
    """Call the user-read API for this user. Returns the allowlisted fields (possibly {}). Raises ProfileFetchError."""
    if not settings.user_profile_enabled:
        raise ProfileFetchError("disabled")
    url = (settings.user_api_base_url.rstrip("/")
           + settings.user_api_read_path.format(user_id=quote(user_id, safe="")))
    headers = {"Authorization": f"Bearer {settings.user_api_key.get_secret_value()}"}
    t0, status = time.perf_counter(), "error"
    try:
        resp = await _get_client().get(url, headers=headers)
        status = str(resp.status_code)
        resp.raise_for_status()
        body = resp.json()
        if body.get("responseCode") != "OK":
            status = "bad_response_code"
            raise ValueError("responseCode is not OK")
        return extract_profile(body["result"]["response"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        # httpx's own message contains the URL (so the raw user id): report only the exception type
        raise ProfileFetchError(type(exc).__name__) from None
    finally:
        log.info("user_api status=%s ms=%.1f", status, (time.perf_counter() - t0) * 1000)
