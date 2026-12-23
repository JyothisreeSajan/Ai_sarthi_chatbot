"""The checks of the LLM-behaviour evaluation: evaluate(case, observed) -> list of Check.

Pure functions, no services: tests/test_rag_eval.py fills an Observed from a live run of the LLM call, and the same
checks are unit-tested offline with hand-written observations. Every Check belongs to one of three areas:

    classification  did it search or not, which contentType, search_flag, one search at most
    query           the search query: kept as written, follow-up rewritten, profile used only when it should be
    response        the reply: what it says, what it must not say, language, links, internal terms, JSON format
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from tests.rag_eval_dataset import ANY, PROFILES, EvalCase, profile_values

AREAS = ("classification", "query", "response")
LANGUAGE_SHARE = 0.30  # at least this share of the letters of a reply must be in the script of the message
# Words that tell the user how the answer was made (the answer style rules forbid them)
INTERNAL_TERMS = re.compile(r"knowledge base|search results?|search_courses|retrieved (?:chunks?|items?|results?)"
                            r"|\bchunks?\b|\bthe tool\b", re.I)
_URL = re.compile(r"https?://[^\s)\]>]+")
_LIST_LINE = re.compile(r"^\s*(?:[*\-•]|\d+[.)])\s")
# Scripts that must never appear in a reply to an Indian-government learning assistant (a model glitch if they do)
STRAY_SCRIPTS = {"CYRILLIC", "GREEK", "CJK", "HANGUL", "HIRAGANA", "KATAKANA", "THAI", "HEBREW"}


@dataclass
class Observed:
    """What happened when the LLM call ran for one case."""
    answer: str = ""
    calls: int = 0                                   # search_courses calls that ran
    search_flag: bool = False
    queries: list[str] = field(default_factory=list)  # queries that were searched
    content_type: str | None = None                  # contentType filter that was applied, None when not set
    chunk_urls: list[str] = field(default_factory=list)  # artifactUrl of every retrieved chunk
    format_ok: bool = True                           # the reply was the JSON object the prompt asks for
    error: str | None = None                         # the call raised
    search_error: str | None = None                  # the search tool failed (Qdrant / embedding)
    limit_hit: bool = False                          # the model asked for a second search
    empty_answer: bool = False                       # the SDK stopped on an unanswered tool call
    raw_reply: str = ""                              # exactly what the model returned, before parsing

    @property
    def searched(self) -> bool:
        return self.calls > 0


@dataclass(frozen=True)
class Check:
    area: str
    name: str
    ok: bool
    detail: str = ""


# ---------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------
def normalise(text: str) -> str:
    """For comparing a search query with the user's message: case, spaces and end punctuation do not matter."""
    return " ".join(text.casefold().split()).strip(" ?!.,;:\"'")


def urls_in(text: str) -> list[str]:
    return [u.rstrip(".,;") for u in _URL.findall(text)]


def _script(ch: str) -> str:
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return ""


def prose(text: str) -> str:
    """The model's own sentences: links and list items removed. A list of courses holds course names, which are
    data and often English, so they say nothing about the language the model answered in."""
    lines = [ln for ln in _URL.sub("", text).splitlines() if not _LIST_LINE.match(ln)]
    kept = "\n".join(lines)
    return kept if sum(ch.isalpha() for ch in kept) >= 20 else _URL.sub("", text)  # a reply that is only a list


def script_share(text: str, script: str) -> float:
    """Share of the letters in the model's own sentences that are written in `script`, e.g. "DEVANAGARI"."""
    letters = [ch for ch in prose(text) if ch.isalpha()]
    return sum(_script(ch) == script for ch in letters) / len(letters) if letters else 0.0


def stray_script_words(text: str) -> list[str]:
    """Words that contain a letter of a script that does not belong in the reply (e.g. Cyrillic inside Hindi)."""
    return [w for w in re.findall(r"\w+", text) if any(_script(ch) in STRAY_SCRIPTS for ch in w if ch.isalpha())]


def dominant_script(text: str) -> str | None:
    """The non-Latin script most of the message is written in ("DEVANAGARI", "TAMIL", ...), else None."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return None
    counts: dict[str, int] = {}
    for ch in letters:
        counts[_script(ch)] = counts.get(_script(ch), 0) + 1
    script, n = max(counts.items(), key=lambda kv: kv[1])
    return script if script != "LATIN" and n / len(letters) >= 0.5 else None


def expand(text: str, values: dict[str, str], regex: bool = False) -> str:
    """Replace {designation} {department} {org} {ministry} {name} with the profile value (escaped for a regex)."""
    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in values:
            raise KeyError(f"placeholder {{{key}}} has no value in the case's profile")
        return re.escape(values[key]) if regex else values[key]
    return re.sub(r"\{(designation|department|org|ministry|name)\}", sub, text)


def contains_value(text: str, value: str) -> bool:
    """The profile value appears as whole words (so the name "Ravi" is not found inside "gravity")."""
    return bool(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.I))


# ---------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------
def evaluate(case: EvalCase, obs: Observed) -> list[Check]:
    values = profile_values(PROFILES[case.profile])
    context = f"{case.message} " + " ".join(f"{q} {a}" for q, a in case.history)  # what the user and bot already said
    checks: list[Check] = []

    def add(area: str, name: str, ok: bool, detail: str = "") -> None:
        checks.append(Check(area, name, bool(ok), "" if ok else detail))

    if obs.error:
        add("classification", "ran_without_error", False, obs.error)
        return checks

    # ---------------- classification ----------------
    add("classification", "search_decision", obs.searched == case.search,
        f"{'searched' if obs.searched else 'did not search'}, expected {'a search' if case.search else 'no search'}")
    add("classification", "search_flag", obs.search_flag is case.flag,
        f"search_flag={str(obs.search_flag).lower()}, expected {str(case.flag).lower()}")
    if obs.searched:
        if case.content_type is not ANY:
            add("classification", "content_type", obs.content_type == case.content_type,
                f"contentType={obs.content_type!r}, expected {case.content_type!r}")
        add("classification", "single_search", obs.calls == 1 and not obs.limit_hit,
            f"{obs.calls} search(es), asked for more: {obs.limit_hit}")
        add("classification", "search_worked", obs.search_error is None, f"search failed: {obs.search_error}")

    # ---------------- query ----------------
    if obs.searched and obs.queries:
        query = obs.queries[-1]
        low = query.casefold()
        if case.query_is_message:
            add("query", "complete_question_unchanged", normalise(query) == normalise(case.message),
                f"searched {query!r} instead of the message")
        if case.query_has:
            missing = [w for w in case.query_has
                       if not any(expand(o, values).casefold() in low for o in w.split("|"))]
            add("query", "query_has", not missing, f"query {query!r} lacks {missing}")
        if case.query_lacks:
            found = [w for w in case.query_lacks if expand(w, values).casefold() in low]
            add("query", "query_lacks", not found, f"query {query!r} contains {found}")
        # the profile is used only when the user asks about themselves (and then never the name)
        protected = ["name"] if case.uses_profile else list(values)
        leaked = [k for k in protected if k in values and contains_value(query, values[k])
                  and not contains_value(context, values[k])]
        add("query", "profile_kept_out_of_query", not leaked, f"query {query!r} contains profile {leaked}")

    # ---------------- response ----------------
    answer = obs.answer
    head = obs.raw_reply.strip()[:60]
    add("response", "json_format", obs.format_ok,
        (f"malformed JSON, shown to the user as it is: {head!r}" if head.startswith("{")
         else f"plain text instead of the JSON object (search_flag is lost): {head!r}"))
    add("response", "answered", bool(answer.strip()) and not obs.empty_answer, "empty answer")
    unmatched = [g for g in case.says
                 if not any(re.search(expand(rx, values, regex=True), answer, re.I | re.S) for rx in g)]
    if case.says:
        add("response", "says", not unmatched, f"reply does not say any of {[g[0][:40] for g in unmatched]}...")
    if case.never_says:
        found = [rx for rx in case.never_says if re.search(expand(rx, values, regex=True), answer, re.I | re.S)]
        add("response", "never_says", not found, f"reply contains {found}")
    if case.max_chars:
        add("response", "short_reply", len(answer) <= case.max_chars, f"{len(answer)} characters, max {case.max_chars}")
    script = case.script or dominant_script(case.message)
    if script:
        share = script_share(answer, script)
        add("response", "language", share >= LANGUAGE_SHARE,
            f"only {share:.0%} of the reply is in {script.title()} script")
    stray = stray_script_words(answer)
    add("response", "no_stray_script", not stray, f"characters from another script inside {stray[:3]}")
    internal = INTERNAL_TERMS.search(answer)
    add("response", "no_internal_terms", internal is None, f"reply mentions {internal and internal.group(0)!r}")
    protected = ([] if case.name_ok else ["name"]) if case.uses_profile else list(values)
    leaked = [k for k in protected if k in values and contains_value(answer, values[k])
              and not contains_value(context, values[k])]
    add("response", "profile_not_leaked", not leaked, f"reply contains profile {leaked}")
    allowed = set(obs.chunk_urls) | set(urls_in(context))
    unsupported = [u for u in urls_in(answer) if u not in allowed]
    add("response", "links_supported", not unsupported, f"link not from the results or the conversation: {unsupported[:2]}")
    return checks


def area_status(checks: list[Check], area: str) -> str:
    """PASS / FAIL for one area, "N/A" when none of its checks applied."""
    relevant = [c for c in checks if c.area == area]
    if not relevant:
        return "N/A"
    return "PASS" if all(c.ok for c in relevant) else "FAIL"


def failures(checks: list[Check]) -> list[Check]:
    return [c for c in checks if not c.ok]
