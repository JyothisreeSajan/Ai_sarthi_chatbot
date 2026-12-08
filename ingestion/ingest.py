"""Load a CSV/Excel file into Qdrant with dense + sparse vectors.

Usage:
  python ingestion/ingest.py data/data.csv [--recreate]    # uses DEFAULT_TEXT_COLS + DEFAULT_EMBEDDING_COL
  python ingestion/ingest.py data/data.xlsx --text-cols title description --embedding-col embedding [--recreate]
  python ingestion/ingest.py data/data.csv --embedding-col ""   # embed the text with Vertex AI instead

All other columns are stored in the payload. The joined text is stored as payload["text"].
The dense vector is read from the embedding column (pre-computed, e.g. exported from BigQuery)
instead of calling Vertex AI. The BM25 sparse vector is built locally from the text columns.
"""
import argparse
import hashlib
import os
import uuid

import pandas as pd
from dotenv import load_dotenv
from fastembed import SparseTextEmbedding
from google import genai
from google.genai import types
from qdrant_client import QdrantClient, models

load_dotenv()
COLLECTION = os.environ["COLLECTION_NAME"]
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-multilingual-embedding-002")
DIM, BATCH = 768, 32  # keep batch small: Vertex limits texts/tokens per request
# Defaults for the knowledge-base CSV; override with --text-cols / --embedding-col for other files.
# Changing the text columns changes the point IDs (hash of the text): re-ingest with --recreate.
DEFAULT_TEXT_COLS = ["content", "description"]
DEFAULT_EMBEDDING_COL = "embedding"

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--text-cols", nargs="+", default=DEFAULT_TEXT_COLS,
                help=f"columns joined into the text for the sparse vector and payload['text'] (default: {DEFAULT_TEXT_COLS})")
ap.add_argument("--embedding-col", default=DEFAULT_EMBEDDING_COL,
                help=f"column holding a pre-computed dense embedding, skips Vertex AI (default: {DEFAULT_EMBEDDING_COL!r}; "
                     "pass '' to embed the text with Vertex AI instead)")
ap.add_argument("--recreate", action="store_true", help="drop and recreate the collection")
args = ap.parse_args()


def parse_vec(value, row_no: int) -> list[float]:
    """Accepts a list, or a string like '[0.1, 0.2, ...]' / '0.1 0.2 ...'."""
    if isinstance(value, (list, tuple)):
        vec = [float(x) for x in value]
    else:
        vec = [float(x) for x in str(value).strip().strip("[]").replace(",", " ").split()]
    if len(vec) != DIM:
        raise SystemExit(f"Row {row_no}: embedding has {len(vec)} values, expected {DIM}")
    return vec


df = pd.read_excel(args.file) if args.file.endswith((".xlsx", ".xls")) else pd.read_csv(args.file, encoding_errors="replace")
missing = [c for c in [*args.text_cols, *([args.embedding_col] if args.embedding_col else [])] if c not in df.columns]
if missing:
    raise SystemExit(f"Columns not found: {missing}. Available: {list(df.columns)}")
df = df.fillna("")
# Video/PDF chunks only carry course_id; resolve it to the course's name from the Course rows in this file.
if {"course_id", "identifier", "contentType", "name"} <= set(df.columns):
    course_names = {r["identifier"]: str(r["name"]).strip() for _, r in df[df["contentType"] == "Course"].iterrows()}
    df["course_name"] = df["course_id"].map(course_names).fillna("")
texts =[" | ".join(f"{c}: {r[c]}" for c in args.text_cols) for _, r in df.iterrows()]

qdrant = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY") or None)
llm = None if args.embedding_col else genai.Client(
    vertexai=True, project=os.environ["GCP_PROJECT"], location=os.getenv("GCP_LOCATION", "us-central1"))
sparse_model = SparseTextEmbedding("Qdrant/bm25")

if args.recreate and qdrant.collection_exists(COLLECTION):
    qdrant.delete_collection(COLLECTION)
if not qdrant.collection_exists(COLLECTION):
    qdrant.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # metadata filters (see main.py build_filter) run inside Qdrant; index the filtered field
    qdrant.create_payload_index(COLLECTION, "language", models.PayloadSchemaType.KEYWORD)

for i in range(0, len(texts), BATCH):
    chunk = texts[i:i + BATCH]
    if args.embedding_col:
        dense = [parse_vec(df.iloc[i + j][args.embedding_col], i + j + 2) for j in range(len(chunk))]  # +2 = Excel row no.
    else:
        dense = [e.values for e in llm.models.embed_content(
            model=EMBED_MODEL, contents=chunk,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")).embeddings]
    sparse = list(sparse_model.embed(chunk))
    points = []
    for j, text in enumerate(chunk):
        row = df.iloc[i + j].to_dict()
        row.pop(args.embedding_col, None)  # don't store the vector twice
        pid = str(uuid.UUID(hashlib.md5(text.encode()).hexdigest()))  # deterministic -> re-runs don't duplicate
        points.append(models.PointStruct(
            id=pid,
            vector={
                "dense": dense[j],
                "sparse": models.SparseVector(indices=sparse[j].indices.tolist(), values=sparse[j].values.tolist()),
            },
            payload={**{k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in row.items()}, "text": text},
        ))
    qdrant.upsert(COLLECTION, points)
    print(f"upserted {min(i + BATCH, len(texts))}/{len(texts)}")
