"""The Vertex AI client (`genai_client`), shared by the agent call (rag/agent.py) and the query embedding (rag/retrieval.py)."""
from google import genai

from ai_search_service.core.config import GCP_LOCATION, GCP_PROJECT

genai_client = genai.Client(vertexai=True, project=GCP_PROJECT, location=GCP_LOCATION)
