"""Settings read from the environment (.env) plus tuning constants. Imported by every other module.

Env-driven values live in the pydantic `Settings` class (validated once at import, so a missing or
invalid value stops the app at startup). The UPPERCASE names below are aliases of those fields, so
the rest of the code keeps importing e.g. `from ai_search_service.core.config import REDIS_URL`.
"""
import logging

from dotenv import load_dotenv
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Loads .env into os.environ. Kept (not just env_file) because Google's client libraries read
# GOOGLE_APPLICATION_CREDENTIALS straight from os.environ.
load_dotenv()

log = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")  # .env also holds keys we don't model

    # ---------- Connections ----------
    redis_url: str
    qdrant_url: str
    qdrant_api_key: str = ""
    database_url: str = ""  # Postgres; optional because the chat API doesn't use it yet
    # Kafka: the chat API publishes one event per /chat response (see events/producer.py).
    kafka_enabled: bool = False  # off by default: with it off the app never touches Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "chat.turns"
    collection_name: str
    gcp_project: str
    gcp_location: str = "us-central1"

    # ---------- Models ----------
    gemini_model: str = "gemma-4-26b-a4b-it-maas"
    embed_model: str = "text-multilingual-embedding-002"
    # Judge LLM for the RAGAS evaluation in tests/test_rag_eval.py (not used by the chat API). Prefer a model
    # different from gemini_model so the answer model does not grade its own answers.
    judge_model: str = "gemma-4-26b-a4b-it-maas"
    judge_location: str = "global"  # some models (e.g. Gemma, gemini-2.5-pro) are not served in regional locations

    # ---------- Chat history ----------
    # Q&A pairs kept in Redis per session (older ones are dropped) and shown to the follow-up prompt.
    # One turn = 2 messages (user + assistant).
    history_turns: int = 2
    history_ttl_seconds: int = 86400

    # ---------- Search tool ----------
    # Max search_courses calls the model may make per question (1 = search once, never retry or refine; the prompt asks for one).
    max_searches: int = 1

    # ---------- Auth (Keycloak / iGOT) ----------
    # The service never issues tokens; it only verifies the one the iGOT frontend sends.
    keycloak_host: str = "https://portal.igotkarmayogi.gov.in"  # no trailing /auth/
    keycloak_realm: str = "sunbird"
    keycloak_jwks_url: str = ""  # optional override
    keycloak_issuer: str = ""  # optional override
    auth_header_name: str = "x-authenticated-user-token"
    auth_disabled: bool = False  # local dev only: the header value is then used as the user id
    auth_test_user_id: str = ""  # used only when auth_disabled and no header is sent
    # Comma-separated role names from the token's user_roles claim. Empty = any logged-in iGOT user.
    # When set, every route behind get_current_user needs at least one of them (403 otherwise).
    auth_required_role: str = ""
    user_id_hmac_key: str  # required: user ids are always HMAC-hashed before they are stored or logged

    # ---------- User profile (iGOT private user-read API) ----------
    # Server-to-server: authenticated by an API key, NOT by the user's token. The user id in the URL must only
    # come from the verified token (core/auth.py), never from the request body.
    user_api_base_url: str = ""  # e.g. https://portal.uat.karmayogibharat.net ; empty = feature off
    user_api_read_path: str = "/api/user/private/v1/read/{user_id}"
    user_api_key: SecretStr = SecretStr("")  # empty = feature off
    user_profile_ttl_seconds: int = 3600
    user_profile_fail_ttl_seconds: int = 60  # after a failed fetch, do not call the API again for this long
    user_profile_timeout_seconds: float = 1.5

    @property
    def required_roles(self) -> list[str]:
        return [r.strip() for r in self.auth_required_role.split(",") if r.strip()]

    @property
    def user_profile_enabled(self) -> bool:
        return bool(self.user_api_base_url.strip() and self.user_api_key.get_secret_value().strip())

    @model_validator(mode="after")
    def _auth_setup(self) -> "Settings":
        if not self.user_id_hmac_key.strip():
            raise ValueError("USER_ID_HMAC_KEY must be set (user ids are always stored HMAC-hashed)")
        realm_base = f"{self.keycloak_host.rstrip('/')}/auth/realms/{self.keycloak_realm}"
        self.keycloak_jwks_url = self.keycloak_jwks_url or f"{realm_base}/protocol/openid-connect/certs"
        self.keycloak_issuer = self.keycloak_issuer or realm_base
        if self.auth_disabled:
            log.warning("AUTH_DISABLED=true: tokens are NOT verified. Never use this outside local dev.")
        return self


settings = Settings()

# ---------- Connections ----------
REDIS_URL = settings.redis_url
QDRANT_URL = settings.qdrant_url
QDRANT_API_KEY = settings.qdrant_api_key or None
COLLECTION = settings.collection_name
GCP_PROJECT = settings.gcp_project
GCP_LOCATION = settings.gcp_location

# ---------- Models ----------
GEMINI_MODEL = settings.gemini_model
EMBED_MODEL = settings.embed_model
JUDGE_MODEL = settings.judge_model
JUDGE_LOCATION = settings.judge_location

# ---------- Retrieval ----------
FETCH_K, TOP_K = 10, 5
MAX_SEARCHES = max(1, settings.max_searches)  # tool-call limit per question; env: MAX_SEARCHES

# ---------- LLM call ----------
LLM_RETRIES = 2        # retries after the first attempt (up to 3 attempts in total)

# ---------- Chat history ----------
HISTORY_TURNS = settings.history_turns
HISTORY_TTL = settings.history_ttl_seconds

# ---------- User profile ----------
PROFILE_TTL = settings.user_profile_ttl_seconds
PROFILE_FAIL_TTL = settings.user_profile_fail_ttl_seconds
PROFILE_TIMEOUT = settings.user_profile_timeout_seconds

# Number of previous sessions shown in the "Previous sessions" list.
# Display size only, not a cap: users can still create any number of sessions.
# Change this value here to show more or fewer.
PREVIOUS_SESSIONS_LIMIT = 3
TITLE_MAX_CHARS = 40
