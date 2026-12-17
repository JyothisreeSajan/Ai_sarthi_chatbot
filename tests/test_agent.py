"""Tests for the prompts (rag/prompts.py) and the user turn built by rag/agent.py. No LLM calls are made.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest

from ai_search_service.rag.agent import _contents, parse_reply
from ai_search_service.rag.prompts import AGENT_SYSTEM_PROMPT, AGENT_USER_PROMPT, fill


class PromptTest(unittest.TestCase):
    def test_agent_user_prompt_is_filled(self):
        text = fill(AGENT_USER_PROMPT, history="H", query="Q {history}")
        self.assertIn("Q {history}", text)  # a placeholder inside a value is left alone
        self.assertNotRegex(text.replace("Q {history}", ""), r"\{(history|query)\}")


class AgentPromptTest(unittest.TestCase):
    def test_agent_system_prompt_is_static_and_starts_with_the_role_and_guardrails(self):
        self.assertTrue(AGENT_SYSTEM_PROMPT.startswith("You are AI Sarthi"))
        self.assertIn("## Guardrails", AGENT_SYSTEM_PROMPT)
        self.assertNotRegex(AGENT_SYSTEM_PROMPT, r"\{(history|query)\}")

    def test_agent_system_prompt_keeps_the_steps_and_filter_rules(self):
        for text in ("search_courses", "contentType", "Already answered", "Bad rewrites",
                     "Tele-MANAS", "Use only the results for platform facts"):
            self.assertIn(text, AGENT_SYSTEM_PROMPT)

    def test_agent_prompt_searches_once_and_replies_contextually_without_results(self):
        self.assertIn("at most ONCE", AGENT_SYSTEM_PROMPT)
        self.assertNotIn("Search again", AGENT_SYSTEM_PROMPT)
        self.assertIn("could not find matching course content", AGENT_SYSTEM_PROMPT)
        self.assertNotIn("language filter was", AGENT_SYSTEM_PROMPT)  # there is no language filter any more
        self.assertNotIn("Please try again later", AGENT_SYSTEM_PROMPT)  # no fixed apology any more

    def test_contents_is_one_user_turn_with_history_and_query(self):
        history = [{"role": "user", "content": "list cyber courses"}, {"role": "assistant", "content": "Course A"}]
        (turn,) = _contents(history, "is it good for {history}?")
        self.assertEqual(turn.role, "user")
        text = turn.parts[0].text
        self.assertIn("user: list cyber courses\nassistant: Course A", text)
        self.assertIn("is it good for {history}?", text)  # a placeholder inside a value is left alone

    def test_contents_new_session_shows_none(self):
        (turn,) = _contents([], "hello")
        self.assertIn("(none)", turn.parts[0].text)


class ParseReplyTest(unittest.TestCase):
    def test_reads_answer_and_flag(self):
        self.assertEqual(parse_reply('{"answer": "Sorry, no.", "search_flag": true}'), ("Sorry, no.", True))
        self.assertEqual(parse_reply('```json\n{"answer": "Hi", "search_flag": false}\n```'), ("Hi", False))

    def test_falls_back_to_raw_text_with_flag_false(self):
        self.assertEqual(parse_reply("plain text reply"), ("plain text reply", False))
        bad = '{"answer": 5, "search_flag": true}'
        self.assertEqual(parse_reply(bad), (bad, False))


if __name__ == "__main__":
    unittest.main()

