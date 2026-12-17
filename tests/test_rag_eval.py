"""End-to-end evaluation of the chatbot with 80 questions, an Excel report and RAGAS scores.

What it does
    * Runs every question in tests/rag_eval_dataset.py through the real pipeline (api._chat: small-talk and
      route detection, LLM search decision, Qdrant retrieval, answer generation).
    * Default questions (small talk, unsafe input, certificate / karma / technical / account, off-topic) are
      checked with assert statements.
    * Content questions (60%; many are in Indian languages, and not only course lookups) are scored with RAGAS,
      with an LLM as the judge: faithfulness (groundedness), context relevance and answer relevance.
    * Writes tests/reports/rag_eval_<time>.xlsx with a "Details" sheet (one row per question) and a
      "Summary" sheet (how good the application is now).

Run (needs Redis, Qdrant and Vertex AI, like the app itself; without RUN_RAG_EVAL=1 only the offline
dataset checks run):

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
import subprocess
import time
import unicodedata
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from ai_search_service.api import ChatRequest, ChatResponse, Timings, _chat
from ai_search_service.core.config import (COLLECTION, EMBED_MODEL, FETCH_K, GCP_LOCATION, GCP_PROJECT, GEMINI_MODEL,
                                           JUDGE_LOCATION, JUDGE_MODEL, TOP_K)
from ai_search_service.rag import retrieval
from ai_search_service.rag.detection.intent import DEFAULT_RESPONSES, Intent, detect_intent
from ai_search_service.rag.detection.route import DEFAULT_RESPONSE, detect_route
from ai_search_service.rag.tools import chunk_header
from ai_search_service.storage import session_store
from tests.rag_eval_dataset import FALLBACK_PREFIX, QUESTIONS, EvalQuestion
from tests.rag_eval_report import METRICS, build_workbook, default_report_path

ROOT = Path(__file__).resolve().parents[1]
EVAL_USER = "rag-eval-user"  # stands in for the hashed user id; keeps eval sessions apart from real ones

DEFAULT_QUESTIONS = [q for q in QUESTIONS if q.kind != "content"]
CONTENT_QUESTIONS = [q for q in QUESTIONS if q.kind == "content"]
OUTCOME_FOR_KIND = {"intent": "small_talk", "route": "route_respond", "off_topic": "no_search", "content": "answered"}

requires_services = pytest.mark.skipif(
    os.getenv("RUN_RAG_EVAL") != "1",
    reason="set RUN_RAG_EVAL=1 to run the live evaluation (needs Redis, Qdrant and Vertex AI)")


# ---------------------------------------------------------------------------------------------------------
# Offline checks on the dataset itself (no services needed)
# ---------------------------------------------------------------------------------------------------------
def test_dataset_has_80_questions_with_60_percent_content():
    assert len(QUESTIONS) == 80
    assert len({q.id for q in QUESTIONS}) == 80
    assert len({q.question for q in QUESTIONS}) == 80
    assert len(CONTENT_QUESTIONS) == 48  # 60%


def test_dataset_covers_indian_languages_and_more_than_course_lookup():
    """Guards the variety of the set: many Indian scripts, and content questions that are not course discovery."""
    scripts = {unicodedata.name(ch).split()[0] for q in QUESTIONS for ch in q.question
               if ch.isalpha() and not ch.isascii()}
    assert {"DEVANAGARI", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "BENGALI", "GUJARATI", "GURMUKHI", "ORIYA",
            "ARABIC"} <= scripts, f"missing scripts, only have {sorted(scripts)}"
    content_categories = {q.category for q in CONTENT_QUESTIONS}
    for wanted in ("multi-part question", "specific detail", "procedure / requirements", "scenario / advice",
                   "comparison", "publisher / metadata"):
        assert wanted in content_categories
    discovery = [q for q in CONTENT_QUESTIONS if "discovery" in q.category]
    assert len(discovery) <= 0.2 * len(CONTENT_QUESTIONS), "course discovery should not dominate the content questions"


@pytest.mark.parametrize("q", QUESTIONS, ids=[q.id for q in QUESTIONS])
def test_dataset_expectation_matches_the_detectors(q: EvalQuestion):
    """An expectation in the dataset must agree with the rule-based detectors, or the live test would be wrong."""
    intent = detect_intent(q.question)
    if q.kind == "intent":
        assert intent.value == q.expected
        return
    assert intent is Intent.QUESTION, f"{intent} would answer this before routing"
    category = detect_route(q.question).category
    assert category == (q.expected if q.kind == "route" else None)


# ---------------------------------------------------------------------------------------------------------
# Running the questions through the real pipeline
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Record:
    q: EvalQuestion
    response: ChatResponse | None = None
    outcome: str = "error"
    steps: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    retrievals: list = field(default_factory=list)  # one {"query", "docs"} per retrieval.retrieve call
    wall_ms: float = 0.0
    error: str | None = None

    @property
    def docs(self) -> list[dict]:
        return self.retrievals[-1]["docs"] if self.retrievals else []

    @property
    def is_fallback(self) -> bool:
        return bool(self.response) and self.response.answer.strip().startswith(FALLBACK_PREFIX)


_SINK: contextvars.ContextVar[list | None] = contextvars.ContextVar("retrieval_sink", default=None)


async def _run_one(q: EvalQuestion) -> Record:
    rec = Record(q)
    token = _SINK.set(rec.retrievals)
    session_id = f"rag-eval-{uuid.uuid4().hex}"  # a fresh session per question: no history, new-session path
    req = ChatRequest(session_id=session_id, conversation_id=uuid.uuid4().hex, query=q.question)
    t = Timings(req, EVAL_USER)
    start = time.perf_counter()
    try:
        rec.response = await _chat(req, t)
    except Exception as exc:  # recorded, so one failing question does not stop the run
        rec.error = f"{type(exc).__name__}: {exc}"
    finally:
        rec.wall_ms = round((time.perf_counter() - start) * 1000, 1)
        rec.steps, rec.info = dict(t.steps), dict(t.info)
        rec.outcome = "error" if rec.error else str(t.info.get("outcome", "error"))
        _SINK.reset(token)
        for key in (f"session:{session_id}:messages", f"session:{session_id}:meta"):
            await session_store.rds.delete(key)
    return rec


async def _run_all(concurrency: int) -> list[Record]:
    real_retrieve = retrieval.retrieve

    async def spy(query, t, filters=None):  # records what the answer step was given, without changing anything
        entry = {"query": query, "docs": []}
        if (sink := _SINK.get()) is not None:
            sink.append(entry)
        entry["docs"] = await real_retrieve(query, t, filters)
        return entry["docs"]

    retrieval.retrieve = spy
    try:
        await session_store.rds.ping()
        await retrieval.qdrant.get_collection(COLLECTION)
        gate = asyncio.Semaphore(concurrency)

        async def guarded(q: EvalQuestion) -> Record:
            async with gate:
                return await _run_one(q)

        return list(await asyncio.gather(*(guarded(q) for q in QUESTIONS)))
    finally:
        retrieval.retrieve = real_retrieve
        await session_store.rds.delete(f"user:{EVAL_USER}:recent_sessions")


@pytest.fixture(scope="module")
def records() -> dict[str, Record]:
    if os.getenv("RUN_RAG_EVAL") != "1":
        pytest.skip("RUN_RAG_EVAL=1 not set")
    retrieval.load_models()
    try:
        recs = asyncio.run(_run_all(max(1, int(os.getenv("RAG_EVAL_CONCURRENCY", "1")))))
    except (ConnectionError, OSError) as exc:
        pytest.skip(f"Redis / Qdrant not reachable: {exc!r}")
    return {r.q.id: r for r in recs}


# ---------------------------------------------------------------------------------------------------------
# Assertions (also reused by the report so the Excel shows the same verdicts)
# ---------------------------------------------------------------------------------------------------------
def assert_default_response(q: EvalQuestion, rec: Record) -> None:
    assert rec.error is None, f"{q.id} raised {rec.error}"
    resp = rec.response
    assert resp is not None
    assert rec.outcome == OUTCOME_FOR_KIND[q.kind], f"handled as {rec.outcome!r}, expected {OUTCOME_FOR_KIND[q.kind]!r}"
    assert resp.query == q.question
    # the LLM flags out-of-scope questions (true); small talk and fixed routes never reach it (false)
    assert resp.search_flag is (q.kind == "off_topic")
    assert rec.retrievals == [], "retrieval must not run for a default question"
    assert resp.answer.strip(), "empty answer"
    if q.kind == "intent":
        assert rec.info.get("intent") == q.expected
        assert resp.answer == DEFAULT_RESPONSES[Intent(q.expected)]
        assert resp.retrieved_chunks is None
    elif q.kind == "route":
        assert rec.info.get("route") == f"C.{q.expected}"
        assert resp.answer == DEFAULT_RESPONSE
        assert resp.retrieved_chunks is None
    else:  # off_topic: the LLM writes the reply, so only its shape is checked
        assert resp.retrieved_chunks == []
        assert resp.metadata_filters == []
        assert resp.rewritten_query is None


def assert_content_flow(q: EvalQuestion, rec: Record) -> None:
    assert rec.error is None, f"{q.id} raised {rec.error}"
    resp = rec.response
    assert resp is not None
    assert rec.outcome == "answered", f"handled as {rec.outcome!r}, expected a searched answer"
    assert resp.search_flag is False  # searched, in-scope questions are not out of scope
    assert len(rec.retrievals) == 1, f"retrieval ran {len(rec.retrievals)} times"
    assert rec.docs, "retrieval returned no chunks"
    assert resp.retrieved_chunks is not None and len(resp.retrieved_chunks) == len(rec.docs)
    assert resp.answer.strip(), "empty answer"


@requires_services
@pytest.mark.parametrize("q", DEFAULT_QUESTIONS, ids=[f"{q.id}-{q.category}" for q in DEFAULT_QUESTIONS])
def test_default_question(q: EvalQuestion, records):
    assert_default_response(q, records[q.id])


@requires_services
@pytest.mark.parametrize("q", CONTENT_QUESTIONS, ids=[f"{q.id}-{q.category}" for q in CONTENT_QUESTIONS])
def test_content_question_goes_through_retrieval(q: EvalQuestion, records):
    assert_content_flow(q, records[q.id])


# ---------------------------------------------------------------------------------------------------------
# RAGAS: LLM-as-judge scores for the content questions
# ---------------------------------------------------------------------------------------------------------
def build_contexts(rec: Record) -> list[str]:
    """The Context the answer model saw (api -> agent -> search_courses): a metadata line, then the chunk text."""
    return [f"{chunk_header(d['payload'])}\n{d['text']}" for d in rec.docs]


def score_with_ragas(recs: list[Record]) -> tuple[dict[str, dict], str]:
    """Returns ({question id: {metric: score or None}}, note). Only answered content questions are scored."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextRelevance, Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    targets = [r for r in recs if r.q.kind == "content" and r.outcome == "answered" and not r.is_fallback and r.docs]
    if not targets:
        return {}, "no answered content questions to score"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
        judge = LangchainLLMWrapper(ChatVertexAI(model_name=JUDGE_MODEL, project=GCP_PROJECT,
                                                 location=JUDGE_LOCATION, temperature=0))
        embeddings = LangchainEmbeddingsWrapper(VertexAIEmbeddings(model_name=EMBED_MODEL, project=GCP_PROJECT,
                                                                   location=GCP_LOCATION))
        dataset = EvaluationDataset(samples=[
            SingleTurnSample(user_input=r.q.question, response=r.response.answer, retrieved_contexts=build_contexts(r))
            for r in targets])
        result = evaluate(
            dataset, metrics=[Faithfulness(), ContextRelevance(), ResponseRelevancy()], llm=judge, embeddings=embeddings,
            run_config=RunConfig(max_workers=int(os.getenv("RAG_EVAL_JUDGE_WORKERS", "4")), timeout=240, max_retries=5),
            show_progress=False, raise_exceptions=False)
    frame = result.to_pandas()
    columns = {"faithfulness": "faithfulness", "context_relevance": "nv_context_relevance",
               "answer_relevance": "answer_relevancy"}
    scores: dict[str, dict] = {}
    for rec, (_, row) in zip(targets, frame.iterrows()):
        scores[rec.q.id] = {m: (None if row.get(col) is None or (isinstance(row.get(col), float) and math.isnan(row[col]))
                                else round(float(row[col]), 4)) for m, col in columns.items()}
    return scores, ""


@pytest.fixture(scope="module")
def ragas_scores(records) -> dict[str, dict]:
    scores, _ = score_with_ragas(list(records.values()))
    return scores


# ---------------------------------------------------------------------------------------------------------
# Excel report
# ---------------------------------------------------------------------------------------------------------
def _fmt_filters(filters) -> str:
    if isinstance(filters, dict):
        return ", ".join(f"{k}={v}" for k, v in filters.items())
    return ", ".join(f"{f['field']}={f['value']}" for f in (filters or []))


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _verdict(check, q: EvalQuestion, rec: Record) -> tuple[str, str]:
    try:
        check(q, rec)
        return "PASS", ""
    except AssertionError as exc:
        return "FAIL", str(exc)[:300]


def build_row(rec: Record, scores: dict | None) -> dict:
    q, resp = rec.q, rec.response
    check = assert_default_response if q.kind != "content" else assert_content_flow
    status, message = _verdict(check, q, rec)
    chunks = (resp.retrieved_chunks or []) if resp else []
    similarities = [c.get("similarity") for c in chunks if c.get("similarity") is not None]
    scored = scores or {}
    note = ""
    if q.kind == "content":
        if rec.is_fallback:
            note = "fallback reply: not scored"
        elif rec.outcome != "answered":
            note = f"not scored: handled as {rec.outcome}"
        else:
            missing = [m for m in METRICS if scored.get(m) is None]
            note = f"judge returned no score for: {', '.join(missing)}" if missing else ""
    return {
        "id": q.id, "category": q.category, "question": q.question,
        "expected_path": q.kind, "actual_path": rec.outcome,
        "assertion_status": status, "assertion_message": message,
        "search_flag": resp.search_flag if resp else None,
        "rewritten_query": (resp.rewritten_query if resp else None) or rec.info.get("rewritten_query") or "",
        "filters_requested": _fmt_filters(rec.info.get("filters")),
        "filters_applied": _fmt_filters(resp.metadata_filters if resp else None),
        "answer": resp.answer if resp else (rec.error or ""),
        "is_fallback": rec.is_fallback, "expect_no_answer": q.expect_no_answer,
        "answer_chars": len(resp.answer) if resp else None,
        "chunks_retrieved": len(chunks) if resp and resp.retrieved_chunks is not None else None,
        "chunk_names": " | ".join(str(c.get("Name") or "").strip() for c in chunks),
        "artifact_urls": "\n".join(u for c in chunks if (u := c.get("ArtifactUrl")) and u != "unknown"),
        "top_similarity": round(max(similarities), 4) if similarities else None,
        "links_removed": rec.info.get("links_removed", 0) if q.kind == "content" else None,
        "total_ms": rec.wall_ms, "intent_ms": rec.steps.get("intent_ms"), "route_ms": rec.steps.get("route_ms"),
        "search_decision_ms": rec.steps.get("search_decision_ms"), "retrieve_ms": rec.steps.get("retrieve_ms"),
        "generate_ms": rec.steps.get("generate_ms"), "prompt_chars": rec.info.get("prompt_chars"),
        "faithfulness": scored.get("faithfulness"), "context_relevance": scored.get("context_relevance"),
        "answer_relevance": scored.get("answer_relevance"), "evaluation_note": note,
    }


def build_meta(recs: list[Record]) -> dict:
    dirty = " (uncommitted changes in the working tree)" if _git("status", "--porcelain") else ""
    return {
        "Run time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "Git": f"{_git('rev-parse', '--abbrev-ref', 'HEAD')} @ {_git('rev-parse', '--short', 'HEAD')}{dirty}",
        "Answer model (GEMINI_MODEL)": GEMINI_MODEL,
        "Judge model": f"{JUDGE_MODEL} ({JUDGE_LOCATION})",
        "Embedding model": EMBED_MODEL,
        "Qdrant collection": COLLECTION,
        "Retrieval": f"hybrid dense + BM25 (RRF), fetch {FETCH_K}, keep {TOP_K}",
        "Questions": f"{len(recs)} ({sum(r.q.kind == 'content' for r in recs)} content, "
                     f"{sum(r.q.kind != 'content' for r in recs)} default)",
    }


@requires_services
def test_ragas_metrics_and_excel_report(records, ragas_scores):
    recs = [records[q.id] for q in QUESTIONS]
    rows = [build_row(r, ragas_scores.get(r.q.id)) for r in recs]
    out_dir = Path(os.getenv("RAG_EVAL_OUTPUT_DIR", ROOT / "tests" / "reports"))
    path = build_workbook(rows, build_meta(recs), default_report_path(out_dir))
    print(f"\nExcel report: {path}")

    import openpyxl
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["Details", "Summary"]
    assert wb["Details"].max_row == len(QUESTIONS) + 1  # header + one row per question

    # the judge must have produced scores for (nearly) every answered content question
    answerable = [r for r in recs if r.q.kind == "content" and r.outcome == "answered" and not r.is_fallback]
    fully_scored = [r for r in answerable if all(ragas_scores.get(r.q.id, {}).get(m) is not None for m in METRICS)]
    assert answerable, "no content question was answered"
    assert len(fully_scored) >= 0.8 * len(answerable), \
        f"judge scored only {len(fully_scored)} of {len(answerable)} answered questions"

    # optional quality gates
    for metric, env in (("faithfulness", "RAG_EVAL_MIN_FAITHFULNESS"), ("context_relevance", "RAG_EVAL_MIN_CONTEXT_RELEVANCE"),
                        ("answer_relevance", "RAG_EVAL_MIN_ANSWER_RELEVANCE")):
        if os.getenv(env):
            values = [s[metric] for s in ragas_scores.values() if s.get(metric) is not None]
            mean = sum(values) / len(values)
            assert mean >= float(os.environ[env]), f"mean {metric} {mean:.3f} is below {os.environ[env]}"
