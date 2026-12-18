"""profile_service (cache-or-fetch, one fetch per user, timeouts) and the POST /profile/warm endpoint.

Run from the project root: python -m unittest tests.test_profile_service   (pytest also works)
No Redis, network or server: profile_store and user_api are mocked.
"""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from pydantic import SecretStr

from ai_search_service import api, profile_service
from ai_search_service.clients import user_api
from ai_search_service.core.auth import AuthenticatedUser, get_current_user
from ai_search_service.core.config import settings

USER = AuthenticatedUser(user_id="raw-user-id", token="")
PROFILE = {"designation": "ACCOUNTANT", "orgName": "Dept of Project management"}


class ProfileServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        profile_service._inflight.clear()
        self.store = AsyncMock()
        self.store.get_profile.return_value = None
        self.store.recently_failed.return_value = False
        self.fetch = AsyncMock(return_value=PROFILE)
        for p in (patch.object(profile_service, "profile_store", self.store),
                  patch.object(user_api, "fetch_profile", self.fetch),
                  patch.object(settings, "user_api_base_url", "https://api.test"),
                  patch.object(settings, "user_api_key", SecretStr("k"))):
            p.start()
            self.addCleanup(p.stop)

    async def test_cache_hit_returns_the_profile_without_calling_the_api(self):
        self.store.get_profile.return_value = PROFILE
        pending = await profile_service.ensure(USER)
        self.assertEqual(pending, PROFILE)
        self.assertEqual(await profile_service.wait(pending), PROFILE)
        self.fetch.assert_not_awaited()

    async def test_an_empty_cached_profile_is_still_a_hit(self):
        self.store.get_profile.return_value = {}
        self.assertEqual(await profile_service.ensure(USER), {})
        self.fetch.assert_not_awaited()

    async def test_miss_fetches_with_the_raw_id_and_caches_under_the_hash(self):
        pending = await profile_service.ensure(USER)
        self.assertIsInstance(pending, asyncio.Task)
        self.assertEqual(await profile_service.wait(pending), PROFILE)
        self.fetch.assert_awaited_once_with("raw-user-id")
        self.store.save_profile.assert_awaited_once_with(USER.user_hash, PROFILE)

    async def test_concurrent_callers_share_one_fetch(self):
        async def slow(user_id):
            await asyncio.sleep(0.05)
            return PROFILE

        self.fetch.side_effect = slow
        first, second = await asyncio.gather(profile_service.ensure(USER), profile_service.ensure(USER))
        self.assertIs(first, second)
        self.assertEqual(await profile_service.wait(first), PROFILE)
        self.fetch.assert_awaited_once()

    async def test_inflight_entry_is_removed_when_the_fetch_is_done(self):
        pending = await profile_service.ensure(USER)
        await profile_service.wait(pending)
        await asyncio.sleep(0)  # let the done-callback run
        self.assertEqual(profile_service._inflight, {})

    async def test_api_failure_marks_failed_and_is_not_retried_straight_away(self):
        self.fetch.side_effect = user_api.ProfileFetchError("HTTPStatusError")
        pending = await profile_service.ensure(USER)
        self.assertIsNone(await profile_service.wait(pending))
        self.store.mark_failed.assert_awaited_once_with(USER.user_hash)
        self.store.save_profile.assert_not_awaited()

        self.store.recently_failed.return_value = True  # what Redis answers for the next 60 s
        self.fetch.reset_mock()
        self.assertIsNone(await profile_service.ensure(USER))
        self.fetch.assert_not_awaited()

    async def test_unexpected_error_in_the_fetch_never_escapes(self):
        self.fetch.side_effect = RuntimeError("boom")
        pending = await profile_service.ensure(USER)
        self.assertIsNone(await profile_service.wait(pending))

    async def test_redis_write_failure_still_returns_the_profile(self):
        self.store.save_profile.side_effect = ConnectionError("redis down")
        pending = await profile_service.ensure(USER)
        self.assertEqual(await profile_service.wait(pending), PROFILE)

    async def test_wait_times_out_but_the_fetch_keeps_going_and_fills_the_cache(self):
        async def slow(user_id):
            await asyncio.sleep(0.1)
            return PROFILE

        self.fetch.side_effect = slow
        pending = await profile_service.ensure(USER)
        self.assertIsNone(await profile_service.wait(pending, timeout=0.01))  # gave up waiting...
        self.assertEqual(await pending, PROFILE)                              # ...but the fetch was not cancelled
        self.store.save_profile.assert_awaited_once_with(USER.user_hash, PROFILE)

    async def test_feature_off_makes_no_redis_or_api_call(self):
        with patch.object(settings, "user_api_key", SecretStr("")):
            self.assertIsNone(await profile_service.ensure(USER))
        self.store.get_profile.assert_not_awaited()
        self.fetch.assert_not_awaited()

    async def test_redis_down_means_no_profile_not_a_crash(self):
        self.store.get_profile.side_effect = ConnectionError("redis down")
        self.assertIsNone(await profile_service.ensure(USER))
        self.fetch.assert_not_awaited()


class WarmEndpointTests(unittest.TestCase):
    def tearDown(self):
        api.app.dependency_overrides.clear()

    def test_returns_202_at_once_and_starts_the_profile_load(self):
        api.app.dependency_overrides[get_current_user] = lambda: USER
        with patch.object(profile_service, "ensure", AsyncMock(return_value=None)) as ensure:
            resp = TestClient(api.app).post("/profile/warm")
        self.assertEqual(resp.status_code, 202)
        ensure.assert_awaited_once_with(USER)

    def test_requires_a_logged_in_user(self):
        with patch.object(settings, "auth_disabled", False), \
                patch.object(profile_service, "ensure", AsyncMock()) as ensure:
            resp = TestClient(api.app).post("/profile/warm")
        self.assertEqual(resp.status_code, 401)
        ensure.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
