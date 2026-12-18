"""Keycloak JWT validation. The service never issues tokens; it only verifies the token the iGOT
frontend sends in the x-authenticated-user-token header, so only real iGOT users get in.

Rule for the rest of the code: the raw user UUID (`AuthenticatedUser.user_id`) is for calls to iGOT APIs only.
Anything that is stored, cached or logged (Redis keys, session owner, log lines) uses
`AuthenticatedUser.user_hash`, the HMAC-SHA256 of the UUID.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader
from jwt.algorithms import RSAAlgorithm

from ai_search_service.core.config import settings

log = logging.getLogger(__name__)
_auth_token_header = APIKeyHeader(name=settings.auth_header_name, auto_error=False)


# ── Keycloak public keys (JWKS), cached by kid ───────────────────────────────
# Refresh only on an unknown kid, at most once per _MIN_JWKS_REFRESH_SECONDS, so random kids
# can't hammer Keycloak. Misses are never cached.
_MIN_JWKS_REFRESH_SECONDS = 30.0
_public_keys: dict[str, Any] = {}
_jwks_lock = asyncio.Lock()
_last_jwks_fetch = float("-inf")


async def _fetch_public_keys() -> None:
    """Download the JWKS from Keycloak and replace the cache (replace, don't merge, so
    rotated-out keys stop being trusted)."""
    global _public_keys, _last_jwks_fetch
    _last_jwks_fetch = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(settings.keycloak_jwks_url)
            resp.raise_for_status()
        _public_keys = {
            k["kid"]: RSAAlgorithm.from_jwk(json.dumps(k))
            for k in resp.json().get("keys", [])
            if k.get("kid") and k.get("kty") == "RSA"
        }
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        log.error("[auth] JWKS refresh failed: %s", exc)
        return
    log.info("[auth] JWKS refreshed, %d key(s)", len(_public_keys))


async def _get_public_key(kid: str) -> Any | None:
    """Public key for this kid, or None if Keycloak doesn't know it."""
    if (key := _public_keys.get(kid)) is not None:
        return key
    async with _jwks_lock:
        if (key := _public_keys.get(kid)) is not None:  # another request refreshed while we waited
            return key
        if time.monotonic() - _last_jwks_fetch < _MIN_JWKS_REFRESH_SECONDS:
            return None
        await _fetch_public_keys()
    return _public_keys.get(kid)


# ── Result object ────────────────────────────────────────────────────────────
def hash_user_id(user_id: str) -> str:
    """HMAC-SHA256 of the user id. Deterministic, so the same user always maps to the same value."""
    return hmac.new(settings.user_id_hmac_key.encode(), user_id.encode(), hashlib.sha256).hexdigest()


@dataclass
class AuthenticatedUser:
    # repr=False on both, so a logged `user` object or a traceback with locals never prints them
    user_id: str = field(repr=False)  # clean UUID from the sub claim. For downstream iGOT calls only; never store or log it
    token: str = field(repr=False)  # raw JWT, forward to downstream Karmayogi APIs; never store or log it
    claims: dict[str, Any] = field(default_factory=dict)

    @property
    def user_hash(self) -> str:
        """Use this for Redis keys, session ownership and log lines."""
        return hash_user_id(self.user_id)

    @property
    def roles(self) -> list[str]:
        return self.claims.get("user_roles", [])


def _unauthorized_error(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail)


def parse_user_id_from_sub(sub: str) -> str:
    """iGOT sub format is 'f:<federation-id>:<user-uuid>'."""
    return sub.split(":")[-1]


# ── FastAPI dependencies ─────────────────────────────────────────────────────
async def get_current_user(token: str | None = Depends(_auth_token_header)) -> AuthenticatedUser:
    """Any logged-in iGOT user (who holds AUTH_REQUIRED_ROLE, when that is set).
    Raises 401 for a missing, invalid or expired token and 403 for a missing role."""
    if settings.auth_disabled:  # local dev only: the header value (or the test id) is the user id
        uid = (token or "").strip() or settings.auth_test_user_id or "dev-stub"
        return AuthenticatedUser(user_id=uid, token="", claims={"sub": uid, "user_roles": []})

    # 1. Token must be present
    if not token or not token.strip():
        raise _unauthorized_error(f"Missing authentication token (header: {settings.auth_header_name})")
    token = token.strip()

    # 2. Read the kid from the (still unverified) header
    try:
        kid = jwt.get_unverified_header(token).get("kid")
    except jwt.DecodeError:
        raise _unauthorized_error("Malformed token")
    if not kid:
        raise _unauthorized_error("Token header missing 'kid'")

    # 3. Fetch the Keycloak public key for that kid (cached)
    public_key = await _get_public_key(kid)
    if public_key is None:
        raise _unauthorized_error("Unknown signing key")

    # 4. Verify signature, expiry and issuer (exp, sub and iss must be present)
    try:
        claims = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            issuer=settings.keycloak_issuer,
            options={"require": ["exp", "sub", "iss"], "verify_aud": False},
        )
    except jwt.ExpiredSignatureError:
        raise _unauthorized_error("Token has expired")
    except jwt.InvalidTokenError as exc:
        log.warning("[auth] invalid token: %s", exc)
        raise _unauthorized_error("Invalid token")

    # 5. Get the user id from the sub claim
    user_id = parse_user_id_from_sub(claims["sub"])
    if not user_id:
        raise _unauthorized_error("Token 'sub' claim is empty")
    user = AuthenticatedUser(user_id=user_id, token=token, claims=claims)

    # 6. Enforce the required roles, if any are configured
    if settings.required_roles and not any(r in user.roles for r in settings.required_roles):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Missing required role")
    return user


def require_any_role(*required: str) -> Callable[..., AuthenticatedUser]:
    """Logged-in user who has at least one of the given roles (for admin routes)."""

    async def _role_checker(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if not any(r in user.roles for r in required):
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Missing required role")
        return user

    return _role_checker
