"""Tests for the prompts (rag/prompts.py) and the user turn built by rag/agent.py. No LLM calls are made.

Run from the project root: python -m unittest discover -s tests -t .   (pytest also works)
"""
import unittest

from ai_search_service.rag.agent import _contents, parse_reply
from ai_search_service.rag.prompts import AGENT_SYSTEM_PROMPT, AGENT_USER_PROMPT, fill


class PromptTest(unittest.TestCase):
    def test_agent_user_prompt_is_filled(self):
        text = fill(AGENT_USER_PROMPT, history="H", profile="P {profile}", query="Q {history}")
        self.assertIn("Q {history}", text)  # a placeholder inside a value is left alone
        self.assertIn("P {profile}", text)
        self.assertNotRegex(text.replace("Q {history}", "").replace("P {profile}", ""),
                            r"\{(history|profile|query)\}")


class AgentPromptTest(unittest.TestCase):
    def test_agent_system_prompt_is_static_and_starts_with_the_role_and_guardrails(self):
        self.assertTrue(AGENT_SYSTEM_PROMPT.startswith("You are AI Sarthi"))
        self.assertIn("## Guardrails", AGENT_SYSTEM_PROMPT)
        self.assertNotRegex(AGENT_SYSTEM_PROMPT, r"\{(history|profile|query)\}")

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


PROFILE = {"firstName": "Kylie Alsop", "designation": "ACCOUNTANT", "departmentName": "Dept of Project management",
           "orgName": "Org X", "ministryOrStateName": "Karmayogi Bharat",
           "ministryOrStateOrgName": "MSORG-HIDDEN", "sbOrgType": "TYPE-HIDDEN", "sbOrgSubType": "SUB-HIDDEN"}


class ProfilePromptTest(unittest.TestCase):
    """The user's profile goes into the user prompt like the history; the system prompt says when to use it."""

    @staticmethod
    def text(query, profile=PROFILE):
        (turn,) = _contents([], query, profile)
        return turn.parts[0].text

    def test_block_shows_designation_department_organisation_and_ministry_only(self):
        text = self.text("suggest courses for my designation")
        for shown in ("Designation: ACCOUNTANT", "Department: Dept of Project management",
                      "Organisation: Org X", "Ministry/State: Karmayogi Bharat"):
            self.assertIn(shown, text)
        for hidden in ("Kylie", "MSORG-HIDDEN", "TYPE-HIDDEN", "SUB-HIDDEN"):  # name: not asked; the rest: not used yet
            self.assertNotIn(hidden, text)

    def test_name_is_included_only_when_the_message_asks_for_it(self):
        self.assertIn("Name: Kylie Alsop", self.text("what is my name?"))
        self.assertIn("Name: Kylie Alsop", self.text("Who am I?"))
        self.assertNotIn("Kylie", self.text("what is my designation?"))

    def test_missing_profile_and_empty_profile_are_told_apart(self):
        self.assertIn("(not available)", self.text("what is my designation?", None))
        self.assertIn("(not available)", _contents([], "hello")[0].parts[0].text)  # no profile argument at all
        self.assertIn("(no details on record)", self.text("what is my designation?", {}))
        self.assertIn("(no details on record)", self.text("what is my designation?", {"sbOrgType": "ministry"}))

    def test_profile_sits_between_the_conversation_and_the_latest_message(self):
        text = self.text("my question")
        self.assertLess(text.index("Conversation"), text.index("User profile"))
        self.assertLess(text.index("User profile"), text.index("Latest message"))

    def test_system_prompt_has_the_own_details_and_suggestion_cases_in_order(self):
        for case in ("1. Greeting", "2. Distress", "3. Harmful", "4. Own details", "5. Already answered",
                     "6. Suggestions for themselves", "7. Out of scope", "8. Search:"):
            self.assertIn(case, AGENT_SYSTEM_PROMPT)
        self.assertIn("rule 7 (Out of scope)", AGENT_SYSTEM_PROMPT)  # the search_flag rule follows the renumbering
        self.assertNotIn("rule 5", AGENT_SYSTEM_PROMPT)
        self.assertEqual(AGENT_SYSTEM_PROMPT.count("could not fetch their details right now"), 2)
        self.assertIn("try again in a little while", AGENT_SYSTEM_PROMPT)
        self.assertIn("never greet or address the user by name", AGENT_SYSTEM_PROMPT.lower())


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

