"""/chat and the user profile: where the profile is loaded, waited for and handed to the LLM call.

Run from the project root: python -m unittest tests.test_chat_profile   (pytest also works)
No Redis, LLM or network: session_store, profile_service.ensure and run_agent are mocked.
"""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from ai_search_service import api
from ai_search_service.core.auth import AuthenticatedUser
from ai_search_service.rag.tools import SearchState

USER = AuthenticatedUser(user_id="raw-user-id", token="")
PROFILE = {"designation": "ACCOUNTANT", "orgName": "Dept of Project management"}


def _request(query: str):
    req = api.ChatRequest(session_id="s1", conversation_id="c1", query=query)
    return req, api.Timings(req, USER.user_hash)


async def _later(value, delay=0.0):
    await asyncio.sleep(delay)
    return value


class ChatProfileTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.agent = AsyncMock(return_value=("the answer", SearchState()))
        self.ensure = AsyncMock(return_value=PROFILE)  # a Redis hit unless a test says otherwise
        for p in (patch.object(api, "run_agent", self.agent),
                  patch.object(api.profile_service, "ensure", self.ensure),
                  patch.object(api.session_store, "assert_session_access", AsyncMock()),
                  patch.object(api.session_store, "is_new_session", AsyncMock(return_value=True)),
                  patch.object(api.session_store, "load_history", AsyncMock(return_value=[])),
                  patch.object(api.session_store, "save_turn", AsyncMock())):
            p.start()
            self.addCleanup(p.stop)

    def profile_given_to_the_agent(self):
        self.agent.assert_awaited_once()
        history, query, t, profile = self.agent.await_args.args
        return profile

    async def test_cached_profile_reaches_the_llm_call(self):
        req, t = _request("what is my designation?")
        await api._chat(req, t, USER)
        self.ensure.assert_awaited_once_with(USER)
        self.assertEqual(self.profile_given_to_the_agent(), PROFILE)
        self.assertEqual(t.info["profile"], "cache")
        self.assertIn("profile_wait_ms", t.steps)

    async def test_a_running_fetch_is_waited_for(self):
        self.ensure.return_value = asyncio.ensure_future(_later(PROFILE, 0.01))
        req, t = _request("suggest courses for my designation")
        await api._chat(req, t, USER)
        self.assertEqual(self.profile_given_to_the_agent(), PROFILE)
        self.assertEqual(t.info["profile"], "fetched")

    async def test_no_profile_is_passed_as_none(self):
        self.ensure.return_value = None  # feature off, API failed recently, or Redis down
        req, t = _request("what is my designation?")
        await api._chat(req, t, USER)
        self.assertIsNone(self.profile_given_to_the_agent())
        self.assertEqual(t.info["profile"], "none")

    async def test_small_talk_starts_the_load_but_never_waits_for_it(self):
        req, t = _request("hi")
        resp = await api._chat(req, t, USER)
        self.assertEqual(t.info["outcome"], "small_talk")
        self.ensure.assert_awaited_once_with(USER)  # warms the cache for the next question
        self.agent.assert_not_awaited()
        self.assertNotIn("profile_wait_ms", t.steps)
        self.assertEqual(resp.answer, api.DEFAULT_RESPONSES[api.Intent.GREETING])

    async def test_without_a_user_nothing_is_loaded(self):  # the offline evaluation calls _chat(req, t)
        req, t = _request("what is my designation?")
        await api._chat(req, t)
        self.ensure.assert_not_awaited()
        self.assertIsNone(self.profile_given_to_the_agent())


if __name__ == "__main__":
    unittest.main()
