"""Auth tests: token validation, roles, user-id hashing and the JWKS refresh throttle.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
No real Keycloak is needed: tokens are signed with a throwaway RSA key and the key cache is pre-filled.
"""
import asyncio
import time
import unittest
from unittest.mock import AsyncMock, patch

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from ai_search_service.core import auth
from ai_search_service.core.config import settings

_priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
H = settings.auth_header_name


def _token(**over):
    claims = {"sub": "f:abc:user-123", "iss": settings.keycloak_issuer,
              "exp": int(time.time()) + 300, "user_roles": ["PUBLIC"], **over}
    return jwt.encode(claims, _priv, algorithm="RS256", headers={"kid": "k1"})


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/me")
    async def me(u: auth.AuthenticatedUser = Depends(auth.get_current_user)):
        return {"id": u.user_id, "hash": u.user_hash}

    @app.get("/admin")
    async def admin(u: auth.AuthenticatedUser = Depends(auth.require_any_role("ADMIN"))):
        return {"ok": True}

    return app


class AuthRoutesTest(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(settings, "auth_disabled", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        auth._public_keys = {"k1": _priv.public_key()}
        self.client = TestClient(_app())

    def test_valid_token(self):
        body = self.client.get("/me", headers={H: _token()}).json()
        self.assertEqual(body["id"], "user-123")
        self.assertEqual(body["hash"], auth.hash_user_id("user-123"))

    def test_missing_token(self):
        self.assertEqual(self.client.get("/me").status_code, 401)

    def test_expired(self):
        self.assertEqual(self.client.get("/me", headers={H: _token(exp=int(time.time()) - 10)}).status_code, 401)

    def test_bad_issuer(self):
        self.assertEqual(self.client.get("/me", headers={H: _token(iss="https://evil")}).status_code, 401)

    def test_garbage_token(self):
        self.assertEqual(self.client.get("/me", headers={H: "not-a-jwt"}).status_code, 401)

    def test_token_signed_by_other_key(self):
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        forged = jwt.encode({"sub": "x", "iss": settings.keycloak_issuer, "exp": int(time.time()) + 300},
                            other, algorithm="RS256", headers={"kid": "k1"})
        self.assertEqual(self.client.get("/me", headers={H: forged}).status_code, 401)

    def test_hs256_token_rejected(self):
        forged = jwt.encode({"sub": "x", "iss": settings.keycloak_issuer, "exp": int(time.time()) + 300},
                            "secret" * 8, algorithm="HS256", headers={"kid": "k1"})
        self.assertEqual(self.client.get("/me", headers={H: forged}).status_code, 401)

    def test_role_denied_and_ok(self):
        self.assertEqual(self.client.get("/admin", headers={H: _token()}).status_code, 403)
        self.assertEqual(self.client.get("/admin", headers={H: _token(user_roles=["ADMIN"])}).status_code, 200)


class RequiredRoleTest(AuthRoutesTest):
    def test_empty_setting_lets_any_user_in(self):
        with patch.object(settings, "auth_required_role", ""):
            self.assertEqual(self.client.get("/me", headers={H: _token(user_roles=[])}).status_code, 200)

    def test_user_with_required_role_allowed(self):
        with patch.object(settings, "auth_required_role", "CONTENT_CREATOR, PUBLIC"):
            self.assertEqual(self.client.get("/me", headers={H: _token()}).status_code, 200)

    def test_user_without_required_role_gets_403(self):
        with patch.object(settings, "auth_required_role", "CONTENT_CREATOR"):
            self.assertEqual(self.client.get("/me", headers={H: _token()}).status_code, 403)

    def test_not_enforced_when_auth_disabled(self):
        with patch.object(settings, "auth_required_role", "CONTENT_CREATOR"), patch.object(settings, "auth_disabled", True):
            self.assertEqual(self.client.get("/me", headers={H: "dev-user"}).status_code, 200)


class DevBypassTest(unittest.TestCase):
    def test_header_value_is_the_user_when_disabled(self):
        with patch.object(settings, "auth_disabled", True):
            body = TestClient(_app()).get("/me", headers={H: "test-user"}).json()
        self.assertEqual(body["id"], "test-user")


    def test_env_test_user_used_when_no_header(self):
        with patch.object(settings, "auth_disabled", True), patch.object(settings, "auth_test_user_id", "env-user"):
            self.assertEqual(TestClient(_app()).get("/me").json()["id"], "env-user")

    def test_header_wins_over_env_test_user(self):
        with patch.object(settings, "auth_disabled", True), patch.object(settings, "auth_test_user_id", "env-user"):
            self.assertEqual(TestClient(_app()).get("/me", headers={H: "from-frontend"}).json()["id"], "from-frontend")

    def test_env_test_user_ignored_when_auth_enabled(self):
        with patch.object(settings, "auth_disabled", False), patch.object(settings, "auth_test_user_id", "env-user"):
            self.assertEqual(TestClient(_app()).get("/me").status_code, 401)


class HashTest(unittest.TestCase):
    def test_hash_is_stable_keyed_and_hides_the_id(self):
        h = auth.hash_user_id("user-123")
        self.assertEqual(h, auth.hash_user_id("user-123"))
        self.assertNotEqual(h, auth.hash_user_id("user-124"))
        self.assertNotIn("user-123", h)
        with patch.object(settings, "user_id_hmac_key", "another-key"):
            self.assertNotEqual(h, auth.hash_user_id("user-123"))


class SigningKeyCacheTest(unittest.TestCase):
    def test_unknown_kid_refresh_is_throttled(self):
        auth._public_keys = {}
        auth._last_jwks_fetch = float("-inf")
        calls = []

        async def failing_get(self, url):  # Keycloak "down": every fetch fails
            calls.append(url)
            raise auth.httpx.ConnectError("boom")

        with patch.object(auth.httpx.AsyncClient, "get", failing_get):
            for kid in ("a", "b", "c"):
                self.assertIsNone(asyncio.run(auth._get_public_key(kid)))
        self.assertEqual(len(calls), 1)  # later misses are throttled, not sent to Keycloak


if __name__ == "__main__":
    unittest.main()
