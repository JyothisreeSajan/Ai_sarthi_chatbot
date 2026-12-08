"""Rule-based route detection for five iGOT Karmayogi question categories. No LLM involved.

    detect_route("mera certificate nahi aaya")  ->  RouteResult(handler="C.certificate", ...)

Categories: certificate, technical, karma_rank, progress, account. All five get the same
DEFAULT_RESPONSE; the handler id still tells them apart for analytics. Anything else (no category
matched) is handed to the LLM.

Handles English and regional languages written in English letters (Hinglish, Manglish, ...).
Native scripts (Devanagari, Telugu, ...) are not handled yet.

A category matches on a sentence pattern, not on a single word: the message is split into
sentences, and within one sentence a topic word must appear close to a request or problem phrase,
in either order ("certificate ... not ... coming", "how ... get ... certificate"). A bare "certificate"
or "karma points" matches nothing. Categories are checked in the order of CATEGORY_PATTERNS and the
first match wins, so "i completed my course but there is no certificate" is a certificate question.

Run PII masking and the other pre-checks (abuse, small talk, gibberish) before this function: it
only looks for categories and never returns or logs the user's text.

Word syntax (see _alternative): plain words match whole tokens and accept an "s"/"es" plural, and
"stem*" matches any word starting with stem.
"""
import re
from dataclasses import dataclass
from itertools import chain
from typing import Iterable, Literal

# ---------- Normalisation ----------
PERCENT_VALUE = re.compile(r"\b\d{1,3}\s?%")  # "97%" and "97 %" become the word "percent_value"
NON_WORD = re.compile(r"[^\w\s]")  # zero-width characters become spaces
WHITESPACE = re.compile(r"\s+")
ELONGATION = re.compile(r"([^\W\d_])\1{2,}")  # a letter repeated 3+ times: baaad -> baad
SENTENCE_END = re.compile(r"[.!?;\n]+")

# canonical word -> misspellings / alternative spellings
SPELLING_MAP: dict[str, tuple[str, ...]] = {
    "certificate": ("certifecate", "certificat", "certficate", "certifcate", "sartificate",
                    "sartifiket", "sertificate", "cirtificate", "certtifect", "cartificate",
                    "satfiketi", "safitict", "certifiket", "certfiket", "sertifikat"),
    "video": ("vedio", "vidio", "videyo", "vdo", "vidoe"),
    "course": ("cource", "coures", "corse", "cours", "couse", "caurse", "cpurse"),
    "complete": ("complet", "compleat", "comolete", "compleated", "complted", "cmplt"),
    "download": ("dowload", "downlod", "dounload", "daunlod", "dawnload", "donload", "dwonlod"),
    "survey": ("sarvey", "servey", "survay", "surway", "serve"),
    "module": ("modual", "mudel", "moduel", "madyul"),
    "enroll": ("enrol", "enrool", "enrole"),
    "praman_patra": ("pramanpatra", "praman patra", "pramn patr", "praman patr"),
}
SPELLING_FIX = {variant: canonical for canonical, variants in SPELLING_MAP.items()
                for variant in variants}
SPELLING_PATTERN = re.compile(
    rf"\b(?:{'|'.join(map(re.escape, sorted(SPELLING_FIX, key=len, reverse=True)))})\b"
)


def squash(text: str) -> str:
    """Lowercase, drop apostrophes and punctuation, collapse spaces. Words use this too."""
    text = text.lower().replace("'", "").replace("’", "")  # can't -> cant
    text = PERCENT_VALUE.sub(" percent_value ", text)
    return WHITESPACE.sub(" ", NON_WORD.sub(" ", text)).strip()


def normalize(text: str) -> str:
    """squash() plus shrinking stretched letters and fixing known misspellings."""
    text = ELONGATION.sub(r"\1\1", squash(text))
    return SPELLING_PATTERN.sub(lambda match: SPELLING_FIX[match.group()], text)


# ---------- Pattern building blocks ----------
MAX_GAP = 6  # words allowed between the two halves of a pattern


def _alternative(word: str) -> str:
    body = re.escape(squash(word.rstrip("*")))
    if word.endswith("*"):
        return rf"{body}\w*"
    return f"{body}{'(?:e?s)?' if len(word) >= 3 else ''}\\b"


def group(*word_lists: Iterable[str]) -> str:
    """Regex matching any word or phrase of the given lists as whole tokens."""
    alternatives = dict.fromkeys(_alternative(word) for word in chain(*word_lists))
    return rf"\b(?:{'|'.join(alternatives)})"


def near(first: str, second: str) -> str:
    """Regex for two groups within MAX_GAP words of each other, in either order."""
    between = rf"(?: \S+){{0,{MAX_GAP}}} "
    return rf"(?:{first}{between}{second}|{second}{between}{first})"


def adjacent(first: str, second: str, filler: str) -> str:
    """Regex for two groups in that order with at most 3 filler words between them."""
    return rf"{first}(?: {filler}){{0,3}} {second}"


def unless(guard: str, pattern: str) -> str:
    """Regex that matches pattern only in a sentence that does not contain the guard group."""
    return rf"^(?!.*{guard}).*?{pattern}"


# ---------- Words ----------
# Hinglish words come from the spec; the Telugu, Kannada, Tamil and Malayalam ones are the
# spec's native-script words written in English letters.
ASK_WORDS = ("how", "kaise", "kese", "kaha", "kahan", "where", "ela")
NEGATION_WORDS = ("not", "no", "nahi", "nhi", "nahin", "cannot", "can't", "unable", "never",
                  "ledu", "illa", "illai")
TROUBLE_WORDS = ("issue", "problem", "wrong", "incorrect", "missing", "failed", "delay",
                 "delayed")
CONTRAST_WORDS = ("still", "yet", "but", "already")
PROBLEM_WORDS = NEGATION_WORDS + TROUBLE_WORDS + CONTRAST_WORDS
MINE_WORDS = ("my", "mine", "mera", "meri", "mere", "mujhe", "naa", "naku", "nanna", "nanage",
              "enakku", "ente", "enikku")
UPDATE_WORDS = ("updat*", "chang*", "edit*", "correct*", "modif*", "add")

CERTIFICATE_WORDS = ("certificate", "cert", "praman_patra", "pramaan")
CERTIFICATE_ACTION_WORDS = ("download*", "get", "generat*", "print*", "receiv*", "unlock*",
                            "lock*", "survey", "feedback form", "coming", "showing", "available",
                            "aaya", "mila", "milega", "chahiye")

ITEM_WORDS = ("video", "content", "pdf", "module", "scorm", "link", "page", "lesson", "app",
              "website", "site")
ASSESSMENT_WORDS = ("assessment", "test", "exam", "quiz")
FAILURE_WORDS = ("not play*", "not open*", "not load*", "not work*", "not start*", "not submit*",
                 "not display*", "not respond*", "not available", "not showing", "not visible",
                 "not there", "not found", "not appearing", "doesnt work*", "nahi chal*",
                 "nhi chal*", "nahi khul*", "nhi khul*", "chal nahi", "chal nhi", "khul nahi",
                 "khul nhi", "buffer*", "loading", "error", "stuck", "hang*", "blank", "abort*",
                 "crash*", "freez*")
# Small words allowed between an item and a trouble word ("video has an issue", "issue with the
# video"). Words like "solving" are not here, so "problem solving module" is not a trouble report.
BE_HAVE_WORDS = ("is", "are", "was", "were", "has", "have", "had", "having", "getting")
PREPOSITION_WORDS = ("with", "in", "on", "of", "for", "from")
DETERMINER_WORDS = ("a", "an", "the", "this", "that", "my", "some", "any")
# A sentence asking about subject matter is never a trouble report ("what issues does module 3
# cover"); it goes to retrieval.
KNOWLEDGE_QUESTION_WORDS = ("what", "which", "who", "explain", "define", "describe", "difference",
                            "meaning", "tell me about", "summar*", "example*")

KARMA_RANK_WORDS = ("karma point", "karm point", "karma coin", "kp", "badge", "rank", "ranking",
                    "leaderboard")
KARMA_ACTION_WORDS = ("what", "kya", "meaning", "earn*", "get", "credit*", "balance", "total",
                      "less", "kam", "decreas*", "reduc*", "redeem*", "use", "convert*",
                      "benefit*")

PERCENT_WORDS = ("percent_value", "percentage")
DONE_WORDS = ("complet*", "finish*", "done")
PROGRESS_WORDS = ("progress", "pending", "overdue")
COUNT_WORDS = ("kitne", "kitna", "total", "number of")  # "how many" is covered by "how"

CREDENTIAL_WORDS = ("password", "otp", "login", "log in", "sign in")
RECOVER_WORDS = ("forgot", "forget", "forgotten", "reset", "recover", "bhul*", "bhool*")
PROFILE_WORDS = ("profile", "name", "designation", "department", "email", "mobile", "ehrms",
                 "hrms", "mdo", "ministry", "organisation", "transfer")
REGISTER_WORDS = ("regist*", "sign up", "signup")

# ---------- Categories ----------
# Priority order: the first category with a matching sentence wins.
CATEGORY_PATTERNS: dict[str, re.Pattern] = {
    category: re.compile("|".join(patterns))
    for category, patterns in {
        "certificate": (
            near(group(CERTIFICATE_WORDS),
                 group(ASK_WORDS, PROBLEM_WORDS, CERTIFICATE_ACTION_WORDS)),
        ),
        "technical": (
            near(group(ITEM_WORDS, ASSESSMENT_WORDS), group(FAILURE_WORDS)),
            # Trouble words must touch the item itself, and assessments are left out, so content
            # questions and "i failed the exam" are not caught.
            *(unless(group(KNOWLEDGE_QUESTION_WORDS), pattern) for pattern in (
                adjacent(group(ITEM_WORDS), group(TROUBLE_WORDS),
                         group(BE_HAVE_WORDS, DETERMINER_WORDS)),
                adjacent(group(TROUBLE_WORDS), group(ITEM_WORDS),
                         group(PREPOSITION_WORDS, DETERMINER_WORDS)),
            )),
        ),
        "karma_rank": (
            near(group(KARMA_RANK_WORDS),
                 group(ASK_WORDS, PROBLEM_WORDS, MINE_WORDS, UPDATE_WORDS, KARMA_ACTION_WORDS)),
        ),
        "progress": (
            near(group(PERCENT_WORDS), group(DONE_WORDS, PROGRESS_WORDS, ("showing", "stuck",
                                                                           "course"))),
            near(group(DONE_WORDS), group(PROBLEM_WORDS)),
            near(group(DONE_WORDS, PROGRESS_WORDS), group(ASK_WORDS, COUNT_WORDS)),
            near(group(PROGRESS_WORDS), group(MINE_WORDS, PROBLEM_WORDS)),
        ),
        "account": (
            near(group(CREDENTIAL_WORDS),
                 group(ASK_WORDS, PROBLEM_WORDS, UPDATE_WORDS, RECOVER_WORDS)),
            near(group(PROFILE_WORDS), group(PROBLEM_WORDS, UPDATE_WORDS)),
            near(group(REGISTER_WORDS), group(ASK_WORDS, PROBLEM_WORDS)),
        ),
    }.items()
}

# One reply for every category (a redirect to Support AI).
DEFAULT_RESPONSE = ("Thanks for the question. I can only answer questions related to course "
                    "content. Kindly try using Support AI for further assistance.")


# ---------- Detection ----------
@dataclass(frozen=True)
class RouteResult:
    handler: str  # "C.certificate", ..., or "LLM" when no category matched
    tier: Literal["C", "LLM"]
    action: Literal["respond", "route_to_llm"]
    category: str | None
    response: str | None


def detect_category(text: str) -> str | None:
    """The first category (in priority order) with a matching sentence, or None."""
    sentences = [normalize(sentence) for sentence in SENTENCE_END.split(text)]
    return next((category for category, pattern in CATEGORY_PATTERNS.items()
                 if any(pattern.search(sentence) for sentence in sentences)), None)


def detect_route(text: str) -> RouteResult:
    """Classify a user message into one of the five categories (default reply) or the LLM."""
    category = detect_category(text)
    if category is None:
        return RouteResult("LLM", "LLM", "route_to_llm", None, None)
    return RouteResult(f"C.{category}", "C", "respond", category, DEFAULT_RESPONSE)
