"""Settings read from the environment (.env) plus tuning constants. Imported by every other module."""
import os

from dotenv import load_dotenv

load_dotenv()

# ---------- Connections ----------
REDIS_URL = os.environ["REDIS_URL"]
QDRANT_URL = os.environ["QDRANT_URL"]
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.environ["COLLECTION_NAME"]
GCP_PROJECT = os.environ["GCP_PROJECT"]
GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")

# ---------- Models ----------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemma-4-26b-a4b-it-maas")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-multilingual-embedding-002")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_MAX_LEN = int(os.getenv("RERANK_MAX_LEN", "256"))  # tokens per doc; CPU cost grows fast with this

# ---------- Retrieval ----------
FETCH_K, TOP_K = 10, 5

# ---------- LLM decision calls ----------
LLM_RETRIES = 2        # retries after the first attempt (up to 3 attempts in total)

# ---------- Chat history ----------
# Q&A pairs kept in Redis per session (older ones are dropped) and shown to the follow-up prompt.
# One turn = 2 messages (user + assistant).
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "2"))
HISTORY_TTL = int(os.getenv("HISTORY_TTL_SECONDS", "86400"))

# Number of previous sessions shown in the "Previous sessions" list.
# Display size only, not a cap: users can still create any number of sessions.
# Change this value here to show more or fewer.
PREVIOUS_SESSIONS_LIMIT = 3
TITLE_MAX_CHARS = 40
