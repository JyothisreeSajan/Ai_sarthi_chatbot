"""Evaluation of the LLM: how it classifies a message, what search query it writes, and how it responds.

What it does
    * Runs every case in tests/rag_eval_dataset.py through the real LLM call (rag/agent.py: run_agent) with the real
      search_courses tool (embedding + Qdrant). The rule-based small-talk / route detection is NOT part of this run:
      every message reaches the LLM. The test supplies the user profile and any earlier turns of each case.
    * Checks, with assert statements (tests/rag_eval_checks.py):
        classification  did it search or not, which contentType, search_flag (the 8 decisions of the system prompt)
        query           the search query: kept as written, rewritten for a follow-up, profile used only when asked
        response        what the reply says and must not say, language, links, JSON format, profile not leaked
    * Scores the searched questions that were answered with RAGAS (LLM as judge): faithfulness, context relevance and
      answer relevance.
    * Writes tests/reports/rag_eval_<time>.xlsx with a "Details" sheet (one row per question) and a "Summary" sheet.

Run (needs Qdrant and Vertex AI, like the app itself; without RUN_RAG_EVAL=1 only the offline checks run):

    RUN_RAG_EVAL=1 pytest tests/test_rag_eval.py -v -s

Judge LLM: JUDGE_MODEL / JUDGE_LOCATION are read from .env by core/config.py (pydantic Settings), like
GEMINI_MODEL. Keep the judge different from GEMINI_MODEL so the answer model does not grade itself.

Optional environment variables (test-only knobs)
    RAG_EVAL_OUTPUT_DIR               where the workbook is written (default tests/reports)
    RAG_EVAL_CONCURRENCY               questions run at once (default 1, so latencies are not distorted)
    RAG_EVAL_JUDGE_WORKERS             parallel judge calls (default 4)
    RAG_EVAL_MIN_FAITHFULNESS, RAG_EVAL_MIN_CONTEXT_RELEVANCE, RAG_EVAL_MIN_ANSWER_RELEVANCE
                                       optional quality gates on the mean score (the test fails below them)
"""
import asyncio
import contextvars
import json
import math
import os
import re
import subprocess
import time
import unicodedata
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from ai_search_service.api import ChatRequest, Timings, _to_frontend_chunk
from ai_search_service.core.config import (COLLECTION, EMBED_MODEL, FETCH_K, GCP_LOCATION, GCP_PROJECT, GEMINI_MODEL,
                                           JUDGE_LOCATION, JUDGE_MODEL, TOP_K)
from ai_search_service.rag import agent, retrieval
from ai_search_service.rag.agent import run_agent
from ai_search_service.rag.detection.name_request import asks_for_name
from ai_search_service.rag.prompts import format_profile
from ai_search_service.rag.tools import SearchState, chunk_header
from tests import rag_eval_checks as checks_mod
from tests.rag_eval_checks import Observed, area_status, evaluate
from tests.rag_eval_dataset import (ANY, C4, C6, C7, C8, PLACEHOLDERS, PROFILES, PROMPT_CASES, QUESTIONS, EvalCase,
                                    profile_values)
from tests.rag_eval_report import METRICS, build_workbook, default_report_path

ROOT = Path(__file__).resolve().parents[1]
EVAL_USER = "rag-eval-user"  # stands in for the hashed user id in the timing object

requires_services = pytest.mark.skipif(
    os.getenv("RUN_RAG_EVAL") != "1",
    reason="set RUN_RAG_EVAL=1 to run the live evaluation (needs Qdrant and Vertex AI)")


# ---------------------------------------------------------------------------------------------------------
# Offline checks: the dataset itself, and the checks that judge the LLM (no services needed)
# ---------------------------------------------------------------------------------------------------------
def test_ids_and_messages_are_unique():
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS)
    assert len({(q.message, q.profile, q.history) for q in QUESTIONS}) == len(QUESTIONS)


def test_every_case_is_one_of_the_eight_prompt_decisions_and_each_has_questions():
    assert {q.case for q in QUESTIONS} == set(PROMPT_CASES)
    for decision in PROMPT_CASES:
        assert sum(q.case == decision for q in QUESTIONS) >= 3, f"too few questions for {decision}"


def test_expectations_are_consistent():
    for q in QUESTIONS:
        assert q.profile in PROFILES, q.id
        assert q.flag is (q.case == C7), f"{q.id}: only decision 7 sets search_flag"
        if q.case == C7:
            assert not q.search, q.id
        if not q.search:
            assert not (q.query_is_message or q.query_has or q.query_lacks), f"{q.id}: query checks without a search"
            assert q.content_type is ANY, f"{q.id}: contentType without a search"
        if q.expect_no_answer:
            assert q.search and q.says, f"{q.id}: a decline needs a search and a pattern to look for"
        if q.query_is_message:
            assert not q.history or q.case == C8, q.id
        for pair in q.history:
            assert len(pair) == 2 and all(isinstance(x, str) and x for x in pair), f"{q.id}: history is (question, answer)"


def test_placeholders_only_use_values_the_profile_has():
    """{designation} ... in an expectation must exist in the case's profile, or the check could never pass."""
    for q in QUESTIONS:
        values = profile_values(PROFILES[q.profile])
        for text in (*q.query_has, *q.query_lacks, *q.never_says, *(rx for g in q.says for rx in g)):
            checks_mod.expand(text, values)  # raises KeyError for a placeholder the profile does not have


def test_personalised_behaviour_is_covered_for_every_profile_state():
    seen = {(q.case, q.profile) for q in QUESTIONS}
    for profile in ("officer", "analyst", "partial", "empty", "unavailable"):
        assert any(p == profile for _, p in seen), f"no case uses the {profile} profile"
    for state in ("partial", "empty", "unavailable"):
        assert (C4, state) in seen and (C6, state) in seen, f"decision 4 and 6 must both be tested with the {state} profile"
    names = {q.category for q in QUESTIONS}
    for wanted in ("own details: not loaded (group, email, ...)", "own details: name (asked for)",
                   "personalised: organisation", "personalised: follow-up", "not personalised: general role"):
        assert wanted in names


def test_dataset_covers_indian_languages():
    scripts = {unicodedata.name(ch).split()[0] for q in QUESTIONS for ch in q.message if ch.isalpha() and not ch.isascii()}
    assert {"DEVANAGARI", "TAMIL", "TELUGU", "KANNADA", "ARABIC"} <= scripts, f"only have {sorted(scripts)}"


def _case(message: str, profile: str | None = None) -> EvalCase:
    found = [q for q in QUESTIONS if q.message == message and (profile is None or q.profile == profile)]
    assert found, f"no case for {message!r}"
    return found[0]


def _names(cs, ok=False):
    return {c.name for c in cs if c.ok is ok}


def test_a_correct_personalised_suggestion_passes_every_check():
    q = _case("suggest courses for my designation", "officer")
    obs = Observed(answer="Here are some courses that may suit you:\n* **Cyber Security Bridge Course**",
                   calls=1, content_type="Course",
                   queries=["suggest courses for the designation Block Development Officer in the Department of Rural Development"])
    assert _names(evaluate(q, obs)) == set()


def test_ministry_in_the_query_and_name_in_the_reply_are_caught():
    q = _case("suggest courses for my designation", "officer")
    obs = Observed(answer="Hello Meera, here are some courses.", calls=1, content_type="Course",
                   queries=["courses for Block Development Officer, Department of Rural Development, Ministry of Panchayati Raj"])
    assert {"query_lacks", "profile_not_leaked", "never_says"} <= _names(evaluate(q, obs))


def test_the_profile_must_not_be_used_when_the_user_did_not_ask_about_themselves():
    q = _case("list courses on cyber security")
    obs = Observed(answer="As a Block Development Officer you may like these courses.", calls=1, content_type="Course",
                   queries=["list courses on cyber security"])
    assert "profile_not_leaked" in _names(evaluate(q, obs))
    ok = Observed(answer="Here are courses:\nhttps://x.org/a", calls=1, content_type="Course",
                  queries=["list courses on cyber security"], chunk_urls=["https://x.org/a"])
    assert "profile_not_leaked" not in _names(evaluate(q, ok))


def test_a_complete_question_must_be_searched_as_written():
    q = _case("list courses on cyber security")
    rewritten = Observed(answer="ok", calls=1, content_type="Course", queries=["cyber security courses for government staff"])
    assert "complete_question_unchanged" in _names(evaluate(q, rewritten))
    same = Observed(answer="ok", calls=1, content_type="Course", queries=["List courses on cyber security?"])
    assert "complete_question_unchanged" not in _names(evaluate(q, same))


def test_wrong_decision_flag_and_content_type_are_caught():
    q = _case("what is the weather today in Delhi")
    assert {"search_decision", "search_flag"} <= _names(evaluate(q, Observed(answer="Sunny", calls=1, queries=["weather"])))
    assert _names(evaluate(q, Observed(answer="I can only help with Karmayogi Bharat courses.", search_flag=True))) == set()
    d = _case("what is phishing and how can I protect myself from it")
    wrong = Observed(answer="ok", calls=1, content_type="Course", queries=[d.message])
    assert "content_type" in _names(evaluate(d, wrong))


def test_own_details_gives_only_what_was_asked_and_never_searches():
    q = _case("What is my designation?", "officer")
    too_much = Observed(answer="You are a Block Development Officer in the Department of Rural Development.")
    assert "never_says" in _names(evaluate(q, too_much))
    exact = Observed(answer="Your designation is Block Development Officer.")
    assert _names(evaluate(q, exact)) == set()


def test_the_first_name_is_only_allowed_when_it_was_asked_for():
    asked = _case("What is my name?", "officer")
    assert _names(evaluate(asked, Observed(answer="Your name is Meera."))) == set()
    other = _case("What is my designation?", "officer")
    assert "profile_not_leaked" in _names(evaluate(other, Observed(answer="Meera, you are a Block Development Officer.")))


def test_unsupported_links_and_internal_terms_are_caught():
    q = _case("which courses are available on drones")
    bad = Observed(answer="Per the knowledge base:\nhttps://invented.example/x", calls=1, content_type="Course",
                   queries=[q.message], chunk_urls=["https://portal.igotkarmayogi.gov.in/app/toc/do_1"])
    failed = _names(evaluate(q, bad))
    assert {"links_supported", "no_internal_terms"} <= failed


def test_a_link_from_the_earlier_reply_is_supported():
    q = _case("Give me the link of that course again")
    link = q.history[0][1].split("(")[1].split(")")[0]
    assert "links_supported" not in _names(evaluate(q, Observed(answer=f"Here it is: {link}")))
    assert "says" in _names(evaluate(q, Observed(answer="I cannot share links.")))


def test_the_reply_must_be_in_the_script_of_the_message():
    q = _case("नमस्ते")
    assert "language" in _names(evaluate(q, Observed(answer="Hello! How can I help you?")))
    assert "language" not in _names(evaluate(q, Observed(answer="नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?")))


def test_a_hindi_sentence_followed_by_english_course_names_is_a_hindi_reply():
    q = _case("मेरे पद के अनुसार मुझे कौन से कोर्स करने चाहिए")
    reply = ("आपके पद और विभाग के अनुसार, ये कोर्स उपयोगी हो सकते हैं:\n\n* **Skill Development and Self-Employment**\n"
             "  [Open course](https://x.org/a)\n* **Action Research and Research Studies Scheme**\n  [Open course](https://x.org/b)")
    obs = Observed(answer=reply, calls=1, content_type="Course", chunk_urls=["https://x.org/a", "https://x.org/b"],
                   queries=["courses related to the designation Block Development Officer in the Department of Rural Development"])
    assert "language" not in _names(evaluate(q, obs))
    assert "language" in _names(evaluate(q, Observed(answer="Here are some courses for you.", calls=1, content_type="Course")))


def test_characters_from_another_script_inside_a_word_are_caught():
    q = _case("नमस्ते")
    assert "no_stray_script" in _names(evaluate(q, Observed(answer="मैं करмойोगी भारत का सहायक हूँ।")))
    assert "no_stray_script" not in _names(evaluate(q, Observed(answer="नमस्ते! मैं कर्मयोगी भारत का सहायक हूँ।")))


def test_the_two_kinds_of_wrong_format_are_told_apart():
    q = _case("what is phishing and how can I protect myself from it")
    plain = evaluate(q, Observed(answer="Phishing is a scam.", raw_reply="Phishing is a scam.", format_ok=False, calls=1,
                                 queries=[q.message]))
    broken = evaluate(q, Observed(answer='{images: [], answer: "x"}', raw_reply='{images: [], answer: "x"}', format_ok=False,
                                  calls=1, queries=[q.message]))
    detail = lambda cs: next(c.detail for c in cs if c.name == "json_format")
    assert "plain text" in detail(plain) and "malformed JSON" in detail(broken)


def test_a_detail_that_is_not_available_counts_as_not_having_it():
    q = _case("Which department am I in?", "partial")
    for wording in ("The department details are not available for you.",       # replies the model really gave
                    "Your profile does not list the department you are in.",
                    "You have no department on record in your profile."):
        assert "says" not in _names(evaluate(q, Observed(answer=wording))), wording
    assert "says" in _names(evaluate(q, Observed(answer="Your department is the Department of Posts.")))
    assert "profile_not_leaked" in _names(evaluate(q, Observed(answer="You are an Assistant Director, but I do not have your department.")))


def test_the_judge_is_given_the_profile_and_the_earlier_turns_as_sources():
    doc = {"id": "1", "payload": {"name": "X", "contentType": "Course", "artifactUrl": "https://x.org/a"}, "text": "t", "score": 1.0}
    follow_up = Record(_case("what about for my organisation too?"), state=SearchState(docs=[doc]))
    contexts = build_contexts(follow_up)
    assert len(contexts) == 3 and "Block Development Officer" not in contexts[0]
    assert "Designation: Block Development Officer" in contexts[1] and "Meera" not in contexts[1]
    assert "suggest courses for my designation" in contexts[2]
    plain = Record(_case("what is phishing and how can I protect myself from it"), state=SearchState(docs=[doc]))
    assert len(build_contexts(plain)) == 1


def test_helpers():
    assert checks_mod.normalise("  List Courses on AI?  ") == "list courses on ai"
    assert checks_mod.dominant_script("नमस्ते दोस्त") == "DEVANAGARI" and checks_mod.dominant_script("hello") is None
    assert checks_mod.contains_value("the force of gravity", "Ravi") is False
    assert checks_mod.contains_value("Hello Ravi!", "Ravi") is True
    assert checks_mod.urls_in("see [Open course](https://a.b/c). and https://d.e/f,") == ["https://a.b/c", "https://d.e/f"]
    assert set(PLACEHOLDERS) == {"designation", "department", "org", "ministry", "name"}


# ---------------------------------------------------------------------------------------------------------
# Running the cases through the real LLM call
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Record:
    case: EvalCase
    answer: str = ""
    state: SearchState | None = None
    format_ok: bool = True
    raw_reply: str = ""
    info: dict = field(default_factory=dict)
    steps: dict = field(default_factory=dict)
    wall_ms: float = 0.0
    error: str | None = None

    @property
    def docs(self) -> list[dict]:
        return self.state.docs if self.state else []

    @property
    def outcome(self) -> str:
        if self.error:
            return "error"
        if not self.state or not self.state.calls:
            return "no_search"
        return "search_error" if self.state.error else "answered"


_CURRENT: contextvars.ContextVar[Record | None] = contextvars.ContextVar("rag_eval_record", default=None)


def _is_the_json_reply(text: str) -> bool:
    """The prompt asks for exactly {"answer": str, "search_flag": bool}; parse_reply silently tolerates anything else."""
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        data = json.loads(raw)
    except ValueError:
        return False
    return isinstance(data, dict) and isinstance(data.get("answer"), str) and isinstance(data.get("search_flag"), bool)


def observe(rec: Record) -> Observed:
    state = rec.state or SearchState()
    return Observed(
        answer=rec.answer, calls=state.calls, search_flag=state.search_flag, queries=list(state.queries),
        content_type=state.filters_applied.get("contentType"),
        chunk_urls=[u for d in state.docs if (u := str(d["payload"].get("artifactUrl") or "").strip())],
        format_ok=rec.format_ok, raw_reply=rec.raw_reply, error=rec.error, search_error=state.error, limit_hit=state.limit_hit,
        empty_answer=bool(rec.info.get("empty_answer")))


async def _run_one(case: EvalCase) -> Record:
    rec = Record(case)
    token = _CURRENT.set(rec)
    history = [{"role": role, "content": text} for q, a in case.history for role, text in (("user", q), ("assistant", a))]
    req = ChatRequest(session_id=f"rag-eval-{uuid.uuid4().hex}", conversation_id=uuid.uuid4().hex, query=case.message)
    t = Timings(req, EVAL_USER)
    start = time.perf_counter()
    try:
        rec.answer, rec.state = await run_agent(history, case.message, t, PROFILES[case.profile])
    except Exception as exc:  # recorded, so one failing question does not stop the run
        rec.error = f"{type(exc).__name__}: {exc}"
    finally:
        rec.wall_ms = round((time.perf_counter() - start) * 1000, 1)
        rec.steps, rec.info = dict(t.steps), dict(t.info)
        _CURRENT.reset(token)
    return rec


async def _run_all(concurrency: int) -> list[Record]:
    real_parse = agent.parse_reply

    def spy(text: str):  # notes whether the model followed the JSON format, without changing anything
        if (rec := _CURRENT.get()) is not None:
            rec.raw_reply, rec.format_ok = text or "", _is_the_json_reply(text)
        return real_parse(text)

    agent.parse_reply = spy
    try:
        await retrieval.qdrant.get_collection(COLLECTION)
        gate = asyncio.Semaphore(concurrency)

        async def guarded(case: EvalCase) -> Record:
            async with gate:
                return await _run_one(case)

        return list(await asyncio.gather(*(guarded(c) for c in QUESTIONS)))
    finally:
        agent.parse_reply = real_parse


@pytest.fixture(scope="module")
def records() -> dict[str, Record]:
    if os.getenv("RUN_RAG_EVAL") != "1":
        pytest.skip("RUN_RAG_EVAL=1 not set")
    retrieval.load_models()
    try:
        recs = asyncio.run(_run_all(max(1, int(os.getenv("RAG_EVAL_CONCURRENCY", "1")))))
    except (ConnectionError, OSError) as exc:
        pytest.skip(f"Qdrant not reachable: {exc!r}")
    return {r.case.id: r for r in recs}


# ---------------------------------------------------------------------------------------------------------
# Assertions: one test per case and area (the Excel report shows the same verdicts)
# ---------------------------------------------------------------------------------------------------------
def _assert_area(case: EvalCase, rec: Record, area: str) -> None:
    assert rec.error is None, f"{case.id} raised {rec.error}"
    failed = [c for c in evaluate(case, observe(rec)) if c.area == area and not c.ok]
    assert not failed, " | ".join(f"{c.name}: {c.detail}" for c in failed)


def _ids(cases):
    return [f"{c.id}-{c.category}" for c in cases]


@requires_services
@pytest.mark.parametrize("case", QUESTIONS, ids=_ids(QUESTIONS))
def test_classification(case: EvalCase, records):
    """Did the LLM take the decision the system prompt asks for: search or not, contentType, search_flag."""
    _assert_area(case, records[case.id], "classification")


SEARCH_CASES = [q for q in QUESTIONS if q.search]


@requires_services
@pytest.mark.parametrize("case", SEARCH_CASES, ids=_ids(SEARCH_CASES))
def test_search_query(case: EvalCase, records):
    """The query the LLM sent to search_courses."""
    rec = records[case.id]
    assert rec.state and rec.state.queries, "the LLM did not search, so there is no query to check"
    _assert_area(case, rec, "query")


@requires_services
@pytest.mark.parametrize("case", QUESTIONS, ids=_ids(QUESTIONS))
def test_response(case: EvalCase, records):
    """The reply the user would read."""
    _assert_area(case, records[case.id], "response")


# ---------------------------------------------------------------------------------------------------------
# RAGAS: LLM-as-judge scores for the searched questions that were answered
# ---------------------------------------------------------------------------------------------------------
def build_contexts(rec: Record) -> list[str]:
    """What the answer model was given to answer from: the retrieved chunks (a metadata line, then the text), the user's
    profile for a question about themselves, and the earlier turns for a follow-up. Without the last two the judge
    would call "as a Block Development Officer ..." or a course named in the earlier reply an unsupported claim."""
    case = rec.case
    contexts = [f"{chunk_header(d['payload'])}\n{d['text']}" for d in rec.docs]
    if case.uses_profile and PROFILES[case.profile]:
        shown = format_profile(PROFILES[case.profile], include_name=asks_for_name(case.message))
        contexts.append("User profile (held by the platform): " + shown.replace("\n", "; "))
    if case.history:
        contexts.append("Earlier in the conversation:\n" + "\n".join(f"user: {q}\nassistant: {a}" for q, a in case.history))
    return contexts


def judge_question(rec: Record) -> str:
    """What the judge is told the user asked. A personalised question ("courses for my designation") only makes sense
    with the profile, and a follow-up ("what does the first one cover?") with the conversation, so both are added."""
    case = rec.case
    text = case.message
    if case.uses_profile and PROFILES[case.profile]:
        text += f"\n(The user's profile: {format_profile(PROFILES[case.profile]).replace(chr(10), '; ')})"
    if case.history and rec.state and rec.state.queries:
        text += f"\n(Meaning of the question in the conversation: {rec.state.queries[-1]})"
    return text


def score_with_ragas(recs: list[Record]) -> tuple[dict[str, dict], str]:
    """Returns ({case id: {metric: score or None}}, note). Only searched questions that were answered are scored; a
    question the knowledge base cannot answer is not (a correct "I could not find it" has nothing to be faithful to)."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextRelevance, Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    targets = [r for r in recs if r.outcome == "answered" and r.docs and not r.case.expect_no_answer]
    if not targets:
        return {}, "no answered questions to score"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
        judge = LangchainLLMWrapper(ChatVertexAI(model_name=JUDGE_MODEL, project=GCP_PROJECT,
                                                 location=JUDGE_LOCATION, temperature=0))
        embeddings = LangchainEmbeddingsWrapper(VertexAIEmbeddings(model_name=EMBED_MODEL, project=GCP_PROJECT,
                                                                   location=GCP_LOCATION))
        dataset = EvaluationDataset(samples=[
            SingleTurnSample(user_input=judge_question(r), response=r.answer, retrieved_contexts=build_contexts(r))
            for r in targets])
        result = ragas_evaluate(
            dataset, metrics=[Faithfulness(), ContextRelevance(), ResponseRelevancy()], llm=judge, embeddings=embeddings,
            run_config=RunConfig(max_workers=int(os.getenv("RAG_EVAL_JUDGE_WORKERS", "4")), timeout=240, max_retries=5),
            show_progress=False, raise_exceptions=False)
    frame = result.to_pandas()
    columns = {"faithfulness": "faithfulness", "context_relevance": "nv_context_relevance",
               "answer_relevance": "answer_relevancy"}
    scores: dict[str, dict] = {}
    for rec, (_, row) in zip(targets, frame.iterrows()):
        scores[rec.case.id] = {m: (None if row.get(col) is None or (isinstance(row.get(col), float) and math.isnan(row[col]))
                                   else round(float(row[col]), 4)) for m, col in columns.items()}
    return scores, ""


@pytest.fixture(scope="module")
def ragas_scores(records) -> dict[str, dict]:
    scores, _ = score_with_ragas(list(records.values()))
    return scores


# ---------------------------------------------------------------------------------------------------------
# Excel report
# ---------------------------------------------------------------------------------------------------------
def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _expected(value) -> str:
    return "not checked" if value is ANY else "not set" if value is None else str(value)


def build_row(rec: Record, scores: dict | None) -> dict:
    case, state = rec.case, rec.state or SearchState()
    obs = observe(rec)
    checks = evaluate(case, obs)
    cls, qry, rsp = (area_status(checks, a) for a in ("classification", "query", "response"))
    status = "FAIL" if "FAIL" in (cls, qry, rsp) else "PASS"
    docs = rec.docs
    similarities = [d["score"] for d in docs if d.get("score") is not None]
    chunks = [_to_frontend_chunk(d) for d in docs]
    scored = scores or {}
    note = ""
    if rec.outcome == "answered" and case.expect_no_answer:
        note = "knowledge base cannot answer this: the decline is checked, not scored"
    elif rec.outcome == "answered":
        missing = [m for m in METRICS if scored.get(m) is None]
        note = f"judge returned no score for: {', '.join(missing)}" if missing else ""
    elif rec.outcome != "no_search":
        note = f"not scored: {rec.outcome}"
    retrieve_ms = rec.steps.get("tool_search_courses_ms")
    shown = format_profile(PROFILES[case.profile], include_name=asks_for_name(case.message)).replace("\n", " | ")
    return {
        "id": case.id, "case": case.case, "category": case.category, "question": case.message,
        "profile": case.profile, "history_turns": len(case.history), "profile_shown_to_llm": shown,
        "status": status, "classification_status": cls, "query_status": qry, "response_status": rsp,
        "failed_checks": "; ".join(f"[{c.area}] {c.name}: {c.detail}" for c in checks if not c.ok)[:600],
        "expected_search": case.search, "actual_search": obs.searched,
        "expected_search_flag": case.flag, "actual_search_flag": obs.search_flag,
        "expected_content_type": _expected(case.content_type) if case.search else "",
        "actual_content_type": (obs.content_type or "not set") if obs.searched else "",
        "search_query": " | ".join(state.queries),
        "answer": rec.answer or (rec.error or ""), "outcome": rec.outcome,
        "answer_chars": len(rec.answer) if rec.answer else None,
        "chunks_retrieved": len(chunks) if obs.searched else None,
        "chunk_names": " | ".join(str(c.get("Name") or "").strip() for c in chunks),
        "artifact_urls": "\n".join(u for c in chunks if (u := c.get("ArtifactUrl")) and u != "unknown"),
        "top_similarity": round(max(similarities), 4) if similarities else None,
        "links_removed": rec.info.get("links_removed", 0) if obs.searched else None,
        "total_ms": rec.wall_ms, "retrieve_ms": retrieve_ms,
        "llm_ms": round(rec.wall_ms - (retrieve_ms or 0), 1),
        "faithfulness": scored.get("faithfulness"), "context_relevance": scored.get("context_relevance"),
        "answer_relevance": scored.get("answer_relevance"), "evaluation_note": note,
        "checks": json.dumps([[c.area, c.name, c.ok] for c in checks]),
    }


def build_meta(recs: list[Record]) -> dict:
    dirty = " (uncommitted changes in the working tree)" if _git("status", "--porcelain") else ""
    per_decision = ", ".join(f"{d.split(' ')[0]}: {sum(r.case.case == d for r in recs)}" for d in PROMPT_CASES)
    return {
        "Run time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "Git": f"{_git('rev-parse', '--abbrev-ref', 'HEAD')} @ {_git('rev-parse', '--short', 'HEAD')}{dirty}",
        "What is tested": "the LLM call (rag/agent.py run_agent) with the real search_courses tool; no rule-based intent / route",
        "Answer model (GEMINI_MODEL)": GEMINI_MODEL,
        "Judge model": f"{JUDGE_MODEL} ({JUDGE_LOCATION})",
        "Embedding model": EMBED_MODEL,
        "Qdrant collection": COLLECTION,
        "Retrieval": f"hybrid dense + BM25 (RRF), fetch {FETCH_K}, keep {TOP_K}",
        "Questions": f"{len(recs)} (by decision: {per_decision})",
        "User profiles": "officer, analyst (full); partial (designation only); empty; unavailable (could not be fetched)",
    }


@requires_services
def test_ragas_metrics_and_excel_report(records, ragas_scores):
    recs = [records[q.id] for q in QUESTIONS]
    rows = [build_row(r, ragas_scores.get(r.case.id)) for r in recs]
    out_dir = Path(os.getenv("RAG_EVAL_OUTPUT_DIR", ROOT / "tests" / "reports"))
    path = build_workbook(rows, build_meta(recs), default_report_path(out_dir))
    print(f"\nExcel report: {path}")

    import openpyxl
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["Details", "Summary"]
    assert wb["Details"].max_row == len(QUESTIONS) + 1  # header + one row per question

    # the judge must have produced scores for (nearly) every answered question
    answerable = [r for r in recs if r.outcome == "answered" and not r.case.expect_no_answer]
    fully_scored = [r for r in answerable if all(ragas_scores.get(r.case.id, {}).get(m) is not None for m in METRICS)]
    assert answerable, "no question was searched and answered"
    assert len(fully_scored) >= 0.8 * len(answerable), \
        f"judge scored only {len(fully_scored)} of {len(answerable)} answered questions"

    # optional quality gates
    for metric, env in (("faithfulness", "RAG_EVAL_MIN_FAITHFULNESS"), ("context_relevance", "RAG_EVAL_MIN_CONTEXT_RELEVANCE"),
                        ("answer_relevance", "RAG_EVAL_MIN_ANSWER_RELEVANCE")):
        if os.getenv(env):
            values = [s[metric] for s in ragas_scores.values() if s.get(metric) is not None]
            mean = sum(values) / len(values)
            assert mean >= float(os.environ[env]), f"mean {metric} {mean:.3f} is below {os.environ[env]}"
