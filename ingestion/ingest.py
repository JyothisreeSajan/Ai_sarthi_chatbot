"""Load a CSV/Excel file into Qdrant with dense + sparse vectors.

Usage:
  python ingestion/ingest.py data/data.csv --text-cols title description [--recreate]
  python ingestion/ingest.py data/data.xlsx --text-cols title description --embedding-col embedding [--recreate]

All other columns are stored in the payload. The joined text is stored as payload["text"].
With --embedding-col, the dense vector is read from that column (pre-computed, e.g. exported
from BigQuery) instead of calling Vertex AI. The BM25 sparse vector is still built locally.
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

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--text-cols", nargs="+", required=True, help="columns joined into the text to embed")
ap.add_argument("--embedding-col", help="column holding a pre-computed dense embedding (skips Vertex AI)")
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
