"""Load the BigQuery Avro export of kb_ai_master_embeddings into a Qdrant collection.

Pipeline
--------
    Stage       Reads                        Writes
    transform   <input-dir>/*.avro           <output-dir>/*.parquet
    dedupe      <output-dir>/*.parquet       <output-dir>/deduped/*.parquet, plus audit files
    ingest      <output-dir>/deduped/        the Qdrant collection

Usage
-----
    python qdrant_data_ingest.py transform [--force]          # --force: redo files already done
    python qdrant_data_ingest.py dedupe [--set-gap-minutes 10]
    python qdrant_data_ingest.py ingest [--recreate]          # --recreate: empty the collection first
    python qdrant_data_ingest.py all [--force] [--recreate]   # all three stages, in order

    Default folders and the collection name are in the settings below; override them
    with --input-dir, --output-dir and --collection.

Environment (.env, used by ingest only)
---------------------------------------
    QDRANT_URL       required
    QDRANT_API_KEY   only if the Qdrant server requires one
    GCP_PROJECT, GCP_LOCATION, GOOGLE_APPLICATION_CREDENTIALS
                     only if some rows have no embedding and Vertex AI must make one

Code layout
-----------
    1. Load & transform     read Avro records and apply the transform rules   (stage: transform)
    2. Convert to Parquet   write one Parquet file per Avro file              (stage: transform)
    3. De-duplication       keep one row per path                             (stage: dedupe)
    4. Ingestion            load the rows into Qdrant                         (stage: ingest)
    Shared helpers and the command line follow. Inside a section, each function
    sits just above the functions it calls, so it reads top to bottom.

Transform rules
---------------
    course_id                Course: the path. Resource: the text before the first "/"
                             in the path. Any other content type: null.
    artifactUrl              Course: COURSE_ARTIFACT_URL_PREFIX + path. Others: unchanged.
    created_at, timestamp    BigQuery's 0001-01-01 placeholder becomes null.
    contentStart, contentEnd text becomes an integer (video seconds or PDF page number).
    competency_areas, competency_themes, competency_subthemes
                             sorted distinct names taken from the competencies JSON.
    contentType and every other column are kept as they are.

Dedupe rules
------------
    Rows are compared within a group. All "<resource>#chunkN" rows of one resource form
    one group; a path without "#" (a summary row) is a group of its own.

    1. Copies of a path with identical content: the first copy is kept.
    2. A path that still repeats within its group:
       - Group with dated rows: only the newest "set" is kept. A set is one chunking
         run: rows whose consecutive created_at values are at most --set-gap-minutes
         apart. Undated rows and older sets are dropped, even rows whose path does not
         repeat, so no leftovers of an older chunking remain. Inside the newest set,
         the latest copy of each path is kept.
       - Group without dated rows: the copy with the longest content is kept.

    Audit: deduped/_dedupe_dropped_rows.csv lists every dropped row with its reason;
    deduped/_dedupe_resources.csv has one line per group that changed.

Stored in Qdrant
----------------
    point ID   UUIDv5 of the path, so a re-run updates points instead of adding new ones
    dense      the stored 768-value embedding; made with Vertex AI only when missing
    sparse     BM25 over name + content + competency theme and sub-theme names
    payload    every column except embedding (listed below)
    storage    dense vectors and payload on disk, HNSW graph in RAM, no quantization

Payload fields
--------------
    From the export     path, identifier, contentType, primaryCategory, type, mimeType,
                        name, description, content, artifactUrl, contentStart, contentEnd,
                        status, source, purpose, embedding_status, created_at, timestamp,
                        competencies
    Added by transform  course_id, competency_areas, competency_themes, competency_subthemes

    Indexed for filtering: course_id, contentType, primaryCategory, type, mimeType,
    identifier, status, source, competency_areas, competency_themes, competency_subthemes,
    created_at, timestamp, contentStart, contentEnd.

Reliability
-----------
    - Files are written atomically, so a crash never leaves a half-written file.
    - transform skips files already done; ingest resumes from its checkpoint.
    - Network calls are retried with backoff.
    - Rows that cannot be loaded go to deduped/_ingest_rejects_<collection>.jsonl.
    - After ingest, the point count in Qdrant is checked against the rows loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import fastavro
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding

load_dotenv()

log = logging.getLogger("qdrant_data_ingest")


# ==================================================================================================
# SETTINGS
#    Values you may need to change: folders, collection name, model, batch sizes.
# ==================================================================================================

INPUT_DIR = Path("data/ai_master.kb_ai_master_embeddings_bkp")
OUTPUT_DIR = Path("data/processed/kb_ai_master_embeddings")
DEDUPED_SUBDIR = "deduped"
COLLECTION = "kb_ai_master_embeddings"
COURSE_ARTIFACT_URL_PREFIX = "https://portal.igotkarmayogi.gov.in/app/toc/"
SET_GAP_MINUTES = 10  # chosen from the data: one chunking run rarely pauses longer

# Must match how BigQuery made the stored embeddings: this model and no task type.
EMBED_MODEL = "text-multilingual-embedding-002"
EMBED_TASK_TYPE = os.getenv("EMBED_TASK_TYPE") or None
EMBEDDING_DIM = 768

VERTEX_BATCH_SIZE = 16            # Vertex AI limits texts and tokens per request
PARQUET_WRITE_BATCH_SIZE = 2000   # rows held in memory before writing to Parquet
QDRANT_BATCH_SIZE = 256           # default points per Qdrant upsert

# Never change: point IDs are derived from it, so a new value would duplicate every point.
POINT_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "kb_ai_master_embeddings")


# ==================================================================================================
# 1. LOAD & TRANSFORM                                                               stage: transform
#    Read the records of each Avro file and apply the transform rules.
# ==================================================================================================

# Columns of the Avro export, in order.
AVRO_COLUMNS = [
    "embedding", "content", "artifactUrl", "path", "name", "status", "source", "purpose",
    "mimeType", "identifier", "contentType", "embedding_status", "created_at", "contentStart",
    "contentEnd", "description", "timestamp", "primaryCategory", "competencies", "type",
]
TIMESTAMP_COLUMNS = ("created_at", "timestamp")
INTEGER_COLUMNS = ("contentStart", "contentEnd")

# Derived column -> the key whose values it collects from the competencies JSON.
COMPETENCY_COLUMNS = {
    "competency_areas": "competencyAreaName",
    "competency_themes": "competencyThemeName",
    "competency_subthemes": "competencySubThemeName",
}


def read_avro_records(avro_file: Path) -> Iterator[dict]:
    """Yield the records of one Avro file one at a time, after checking its columns."""
    with avro_file.open("rb") as source:
        reader = fastavro.reader(source)
        validate_avro_columns(reader.writer_schema, avro_file)
        yield from reader


def validate_avro_columns(avro_schema: dict, avro_file: Path) -> None:
    """Exit if the Avro columns differ from AVRO_COLUMNS, so no column is silently lost."""
    actual = {field["name"] for field in avro_schema["fields"]}
    missing = set(AVRO_COLUMNS) - actual
    unexpected = actual - set(AVRO_COLUMNS)
    if missing or unexpected:
        raise SystemExit(f"{avro_file.name}: unexpected Avro schema. Missing: {sorted(missing)}; "
                         f"not handled: {sorted(unexpected)}. Update AVRO_COLUMNS first.")


def transform_record(record: dict, stats: Counter) -> dict:
    """Apply every transform rule to one Avro record (in place), count what happened, and return it."""
    stats["rows"] += 1
    stats[f"contentType[{record.get('contentType')}]"] += 1
    set_course_id_and_url(record, stats)
    convert_integer_columns(record, stats)
    clear_placeholder_dates(record, stats)
    fill_competency_columns(record, stats)
    count_invalid_embedding_or_content(record, stats)
    return record


def set_course_id_and_url(record: dict, stats: Counter) -> None:
    """Set course_id from contentType and path; for Courses also set the portal URL as artifactUrl."""
    content_type = (record.get("contentType") or "").strip().lower()
    path = (record.get("path") or "").strip()
    record["course_id"] = None

    if content_type == "course":
        if path:
            record["course_id"] = path
            record["artifactUrl"] = COURSE_ARTIFACT_URL_PREFIX + path
        else:
            stats["course_without_path"] += 1
    elif content_type == "resource":
        course_id = path.split("/", 1)[0] if "/" in path else ""
        if course_id:
            record["course_id"] = course_id
        else:
            stats["resource_path_without_course_id"] += 1
    else:
        stats["contentType_not_course_or_resource"] += 1


def convert_integer_columns(record: dict, stats: Counter) -> None:
    """Turn text such as "120" or "120.0" into integers; text that is not a number becomes null."""
    for column in INTEGER_COLUMNS:
        raw = record.get(column)
        record[column] = parse_int(raw)
        if record[column] is None and str(raw or "").strip():
            stats[f"{column}_not_a_number_set_empty"] += 1


def parse_int(value) -> int | None:
    """Whole number from text such as "120" or "120.0"; None if empty or not a finite number."""
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError, OverflowError):
        return None


def clear_placeholder_dates(record: dict, stats: Counter) -> None:
    """Replace BigQuery's 0001-01-01 placeholder date with null."""
    for column in TIMESTAMP_COLUMNS:
        value = record.get(column)
        if value is not None and value.year == 1:
            record[column] = None
            stats[f"{column}_placeholder_set_empty"] += 1


def fill_competency_columns(record: dict, stats: Counter) -> None:
    """Fill the competency name lists from the competencies JSON; leave them null if it is empty or invalid."""
    for column in COMPETENCY_COLUMNS:
        record[column] = None
    raw = record.get("competencies") or ""
    if not raw.strip():
        return
    try:
        record.update(parse_competency_names(raw))
        stats["competencies_parsed"] += 1
    except (json.JSONDecodeError, TypeError):
        stats["competencies_not_valid_json"] += 1


def parse_competency_names(competencies_json: str) -> dict[str, list[str] | None]:
    """For each competency column, the sorted distinct names found in the JSON list (None if there are none)."""
    items = [item for item in json.loads(competencies_json) if isinstance(item, dict)]
    names = {}
    for column, json_key in COMPETENCY_COLUMNS.items():
        distinct = {item[json_key] for item in items if item.get(json_key)}
        names[column] = sorted(distinct) or None
    return names


def count_invalid_embedding_or_content(record: dict, stats: Counter) -> None:
    """Count rows whose embedding or content cannot be used as is."""
    embedding_length = len(record.get("embedding") or [])
    if embedding_length == 0:
        stats["embedding_missing"] += 1
    elif embedding_length != EMBEDDING_DIM:
        stats["embedding_wrong_dimension"] += 1
    if not (record.get("content") or "").strip():
        stats["content_empty"] += 1


# ==================================================================================================
# 2. CONVERT TO PARQUET                                                             stage: transform
#    Write one Parquet file per Avro file (data-000000000042.avro -> data-000000000042.parquet), record by
#    record. BigQuery splits a large export into many Avro files, so there are many Parquet files.
# ==================================================================================================

PARQUET_COLUMNS = AVRO_COLUMNS + ["course_id", *COMPETENCY_COLUMNS]


def parquet_column_type(column: str) -> pa.DataType:
    """Type of a Parquet column. Fixed up front so every file gets the same schema."""
    if column == "embedding":
        return pa.list_(pa.float32())
    if column in TIMESTAMP_COLUMNS:
        return pa.timestamp("us", tz="UTC")
    if column in INTEGER_COLUMNS:
        return pa.int64()
    if column in COMPETENCY_COLUMNS:
        return pa.list_(pa.string())
    return pa.string()


PARQUET_SCHEMA = pa.schema([(column, parquet_column_type(column)) for column in PARQUET_COLUMNS])


def run_transform(input_dir: Path, output_dir: Path, force: bool) -> None:
    """Transform each Avro file not transformed yet (every file with force); write _transform_report.json."""
    avro_files = sorted(input_dir.glob("*.avro"))
    if not avro_files:
        raise SystemExit(f"No .avro files found in {input_dir}")
    report_path = output_dir / "_transform_report.json"
    stats_per_file = read_json(report_path, default={}).get("files", {})

    log.info("Transform: %d Avro files from %s -> %s", len(avro_files), input_dir, output_dir)
    for number, avro_file in enumerate(avro_files, 1):
        parquet_file = output_dir / f"{avro_file.stem}.parquet"
        progress = f"[{number}/{len(avro_files)}] {avro_file.name}"
        if parquet_file.exists() and avro_file.name in stats_per_file and not force:
            log.info("%s already transformed, skipping", progress)
            continue
        started = time.time()
        stats_per_file[avro_file.name] = dict(convert_avro_to_parquet(avro_file, parquet_file))
        write_json(report_path, {"files": stats_per_file})  # saved per file, so a rerun resumes here
        log.info("%s: %d rows in %.1fs", progress, stats_per_file[avro_file.name]["rows"], time.time() - started)

    totals = Counter()
    for stats in stats_per_file.values():
        totals.update(stats)
    write_json(report_path, {"totals": dict(totals), "files": stats_per_file})
    log.info("Transform totals:\n%s", json.dumps(dict(sorted(totals.items())), indent=2))
    log_data_quality_warnings(totals)


def convert_avro_to_parquet(avro_file: Path, parquet_file: Path) -> Counter:
    """Stream one Avro file into a Parquet file, transforming each record on the way; return what was counted."""
    stats = Counter()
    records = (transform_record(record, stats) for record in read_avro_records(avro_file))
    with (atomic_write_path(parquet_file) as temporary,
          pq.ParquetWriter(temporary, PARQUET_SCHEMA, compression="zstd") as writer):
        for batch in batched(records, PARQUET_WRITE_BATCH_SIZE):
            writer.write_table(pa.Table.from_pylist(list(batch), schema=PARQUET_SCHEMA))
    return stats


def log_data_quality_warnings(totals: Counter) -> None:
    """Log a warning for each kind of row that ends up without a course_id or a usable embedding."""
    for key in ("course_without_path", "resource_path_without_course_id",
                "contentType_not_course_or_resource", "embedding_wrong_dimension"):
        if totals.get(key):
            log.warning("%s: %d rows (course_id left null / see rejects at ingest)", key, totals[key])


# ==================================================================================================
# 3. DE-DUPLICATION                                                                    stage: dedupe
#    Keep one row per path and write the result to <output-dir>/deduped/.
# ==================================================================================================

def run_dedupe(output_dir: Path, gap_minutes: float) -> None:
    """Rebuild <output_dir>/deduped/ from the transformed files, with audit files and _dedupe_report.json."""
    parquet_files = list_parquet_files(output_dir, "run the transform stage first.")
    deduped_dir = output_dir / DEDUPED_SUBDIR
    deduped_dir.mkdir(exist_ok=True)

    log.info("Dedupe: reading %d parts", len(parquet_files))
    rows = load_dedupe_rows(parquet_files)
    decisions = mark_rows_to_drop(rows, gap_minutes)

    write_deduped_files(rows, output_dir, deduped_dir)
    remove_ingest_checkpoints(deduped_dir)
    write_dedupe_audit(rows, decisions, deduped_dir)

    report = build_dedupe_report(rows, decisions, gap_minutes)
    write_json(deduped_dir / "_dedupe_report.json", report)
    log.info("Dedupe report:\n%s", json.dumps(report, indent=2))
    log.info("Audit files: %s, %s", deduped_dir / "_dedupe_dropped_rows.csv", deduped_dir / "_dedupe_resources.csv")


def load_dedupe_rows(parquet_files: list[Path]) -> pd.DataFrame:
    """One row per record, with what dedupe needs and a keep flag (initially True) and drop reason."""
    rows = pd.concat([read_dedupe_columns(file) for file in parquet_files], ignore_index=True)
    rows["path"] = rows["path"].fillna("").str.strip()
    rows["group"] = compute_dedupe_groups(rows["path"])
    rows["keep"] = True
    rows["reason"] = ""
    return rows


def read_dedupe_columns(parquet_file: Path) -> pd.DataFrame:
    """The file's rows: file name, row number, path, course, type, date and a fingerprint of the content.

    Only a hash, length and short preview of the content are kept, so memory stays small.
    """
    table = pq.read_table(parquet_file, columns=["path", "course_id", "contentType", "content", "created_at"])
    contents = [content or "" for content in table.column("content").to_pylist()]
    summary = table.drop_columns(["content"]).to_pandas()
    summary.insert(0, "part", parquet_file.name)
    summary.insert(1, "row", range(len(summary)))
    summary["content_hash"] = [hashlib.md5(content.encode()).hexdigest() for content in contents]
    summary["content_len"] = [len(content) for content in contents]
    summary["content_preview"] = [" ".join(content[:200].split()) for content in contents]
    return summary


def compute_dedupe_groups(paths: pd.Series) -> pd.Series:
    """'<resource> [chunks]' for '<resource>#chunkN' paths; the path itself for a path without '#'."""
    resource = paths.str.split("#", n=1).str[0]
    is_chunk = paths.str.contains("#", regex=False)
    return resource.where(~is_chunk, resource + " [chunks]")


def mark_rows_to_drop(rows: pd.DataFrame, gap_minutes: float) -> pd.DataFrame:
    """Set keep/reason in rows by the dedupe rules; return one decision per group that had differing copies."""
    identical = rows.duplicated(["path", "content_hash"])
    mark_dropped(rows, rows.index[identical], "identical copy of an earlier row")

    remaining = rows[rows["keep"]]
    groups_with_repeats = remaining.loc[remaining["path"].duplicated(keep=False), "group"].unique()
    set_gap = pd.Timedelta(minutes=gap_minutes)
    decisions = [resolve_group_duplicates(rows, group, group_rows, set_gap)
                 for group, group_rows in remaining[remaining["group"].isin(groups_with_repeats)].groupby("group")]

    kept_paths = rows.loc[rows["keep"], "path"]
    if kept_paths.duplicated().any():
        example = kept_paths[kept_paths.duplicated()].iloc[0]
        raise SystemExit(f"Bug: paths still repeat after de-duplication, e.g. {example}")
    return pd.DataFrame(decisions)


def resolve_group_duplicates(rows: pd.DataFrame, group: str, group_rows: pd.DataFrame,
                             set_gap: pd.Timedelta) -> dict:
    """Mark which rows of one group to drop; return the decision with before and after counts."""
    dated = group_rows[group_rows["created_at"].notna()].sort_values("created_at", kind="stable")
    decision = {
        "group": group,
        "course_id": group_rows["course_id"].iloc[0],
        "contentType": group_rows["contentType"].iloc[0],
        "rows_before": len(group_rows),
        "chunk_ids_before": group_rows["path"].nunique(),
        "undated_rows": len(group_rows) - len(dated),
    }
    if len(dated):
        decision.update(keep_newest_dated_set(rows, group_rows, dated, set_gap))
    else:
        decision.update(keep_longest_copies(rows, group_rows))

    kept = group_rows[rows.loc[group_rows.index, "keep"]]
    decision["rows_after"] = len(kept)
    decision["chunk_ids_after"] = kept["path"].nunique()
    decision["chunk_ids_no_longer_present"] = decision["chunk_ids_before"] - decision["chunk_ids_after"]
    return decision


def keep_newest_dated_set(rows: pd.DataFrame, group_rows: pd.DataFrame, dated: pd.DataFrame,
                          set_gap: pd.Timedelta) -> dict:
    """Drop undated rows and older dated sets; in the newest set keep the latest copy of each path."""
    # A new set starts wherever the time since the previous row is more than set_gap.
    set_numbers = (dated["created_at"].diff() > set_gap).cumsum()
    newest_number = set_numbers.iat[-1]
    newest_set = dated[set_numbers == newest_number]
    older_sets = dated[set_numbers < newest_number]

    undated = group_rows.index.difference(dated.index)
    mark_dropped(rows, undated, "older set: no created_at, while the resource has a dated set")
    mark_dropped(rows, older_sets.index,
                 "older dated set, created " + older_sets["created_at"].dt.strftime("%Y-%m-%d %H:%M"))
    keep_first_copy_per_path(rows, newest_set, sort_by=["created_at", "content_len"],
                             reason="older copy inside the newest dated set")
    return {
        "decision": "kept newest dated set",
        "dated_sets_found": int(newest_number) + 1,
        "kept_set_from": newest_set["created_at"].min(),
        "kept_set_to": newest_set["created_at"].max(),
    }


def keep_longest_copies(rows: pd.DataFrame, group_rows: pd.DataFrame) -> dict:
    """For a group without dates, keep the copy of each path with the longest content."""
    keep_first_copy_per_path(rows, group_rows, sort_by=["content_len"],
                             reason="shorter copy (resource has no dates; longest text kept)")
    return {
        "decision": "no dates: kept longest copy per path",
        "dated_sets_found": 0,
        "kept_set_from": None,
        "kept_set_to": None,
    }


def keep_first_copy_per_path(rows: pd.DataFrame, candidates: pd.DataFrame, sort_by: list[str], reason: str) -> None:
    """Sort candidates by sort_by, highest first; keep the first copy of each path and drop the others."""
    ordered = candidates.sort_values(sort_by, ascending=False, kind="stable")
    mark_dropped(rows, ordered.index[ordered["path"].duplicated()], reason)


def mark_dropped(rows: pd.DataFrame, index: pd.Index, reason: str | pd.Series) -> None:
    """Mark rows at index as dropped, with one reason for all or a reason per row."""
    rows.loc[index, "keep"] = False
    rows.loc[index, "reason"] = reason


def write_deduped_files(rows: pd.DataFrame, source_dir: Path, deduped_dir: Path) -> None:
    """Write each transformed file again into deduped_dir, without its dropped rows."""
    for stale in deduped_dir.glob("*.parquet"):
        stale.unlink()
    for file_name, file_rows in rows.groupby("part"):
        keep_mask = pa.array(file_rows.sort_values("row")["keep"].to_numpy())
        kept_table = pq.read_table(source_dir / file_name).filter(keep_mask)
        with atomic_write_path(deduped_dir / file_name) as temporary:
            pq.write_table(kept_table, temporary, compression="zstd")


def remove_ingest_checkpoints(deduped_dir: Path) -> None:
    """Delete ingest checkpoints: they describe data that has just changed."""
    for checkpoint in deduped_dir.glob("_ingest_checkpoint_*.json"):
        checkpoint.unlink()
        log.warning("Removed %s: the de-duplicated data changed, so ingest starts over "
                    "(use --recreate if the collection already holds dropped rows)", checkpoint.name)


def write_dedupe_audit(rows: pd.DataFrame, decisions: pd.DataFrame, deduped_dir: Path) -> None:
    """Write _dedupe_dropped_rows.csv (each dropped row beside the copy kept) and _dedupe_resources.csv."""
    dropped = build_dropped_rows_table(rows)
    dropped.to_csv(deduped_dir / "_dedupe_dropped_rows.csv", index=False)

    if len(decisions):
        decisions = format_date_columns(decisions, ["kept_set_from", "kept_set_to"])
        decisions = decisions.sort_values(["chunk_ids_no_longer_present", "group"], ascending=[False, True])
    decisions.to_csv(deduped_dir / "_dedupe_resources.csv", index=False)


def build_dropped_rows_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Every dropped row, with the file, row, date and length of the copy of its path that was kept (if any)."""
    kept = rows.loc[rows["keep"], ["path", "part", "row", "created_at", "content_len"]].rename(columns={
        "part": "kept_source_file", "row": "kept_row",
        "created_at": "kept_created_at", "content_len": "kept_content_len",
    })
    kept["kept_source_file"] = to_avro_file_names(kept["kept_source_file"])

    dropped = rows.loc[~rows["keep"]].merge(kept, on="path", how="left")
    dropped["source_file"] = to_avro_file_names(dropped["part"])
    dropped["path_still_present"] = dropped["kept_row"].notna()
    dropped["kept_row"] = dropped["kept_row"].astype("Int64")
    dropped = format_date_columns(dropped, ["created_at", "kept_created_at"])

    columns = ["reason", "group", "path", "path_still_present", "course_id", "contentType", "source_file",
               "row", "created_at", "content_len", "content_preview", "kept_source_file", "kept_row",
               "kept_created_at", "kept_content_len"]
    return dropped[columns].sort_values(["group", "path", "row"])


def to_avro_file_names(parquet_names: pd.Series) -> pd.Series:
    """Name of the Avro file each Parquet file was made from."""
    return parquet_names.str.replace(".parquet", ".avro", regex=False)


def format_date_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Format date columns as text, empty where missing."""
    for column in columns:
        df[column] = pd.to_datetime(df[column], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S").fillna("")
    return df


def build_dedupe_report(rows: pd.DataFrame, decisions: pd.DataFrame, gap_minutes: float) -> dict:
    """Summary counts of what dedupe kept and dropped, and why."""
    dropped = rows[~rows["keep"]]
    reasons_without_dates = dropped["reason"].str.replace(r", created .*", "", regex=True)
    groups_by_decision = decisions["decision"].value_counts() if len(decisions) else pd.Series(dtype=int)
    return {
        "rows_before": len(rows),
        "rows_after": len(rows) - len(dropped),
        "rows_dropped": len(dropped),
        "paths_before": int(rows["path"].nunique()),
        "paths_after": int(rows.loc[rows["keep"], "path"].nunique()),
        "dropped_by_reason": {reason: int(n) for reason, n in reasons_without_dates.value_counts().items()},
        "groups_with_differing_copies": len(decisions),
        "groups_by_decision": {decision: int(n) for decision, n in groups_by_decision.items()},
        "set_gap_minutes": gap_minutes,
    }


# ==================================================================================================
# 4. INGESTION                                                                         stage: ingest
#    Load the de-duplicated rows into the Qdrant collection.
# ==================================================================================================

KEYWORD = models.PayloadSchemaType.KEYWORD
DATETIME = models.PayloadSchemaType.DATETIME
INTEGER = models.PayloadSchemaType.INTEGER

# Payload fields indexed in Qdrant so searches can filter on them.
PAYLOAD_INDEXES = {
    "course_id": KEYWORD,
    "contentType": KEYWORD,
    "primaryCategory": KEYWORD,
    "status": KEYWORD,
    "source": KEYWORD,
    "mimeType": KEYWORD,
    "identifier": KEYWORD,
    "type": KEYWORD,
    "competency_areas": KEYWORD,
    "competency_themes": KEYWORD,
    "competency_subthemes": KEYWORD,
    "created_at": DATETIME,
    "timestamp": DATETIME,
    "contentStart": INTEGER,
    "contentEnd": INTEGER,
}


def run_ingest(output_dir: Path, collection: str, recreate: bool, batch_size: int) -> None:
    """Load the de-duplicated files into Qdrant, resuming from the checkpoint, then check the point count."""
    from fastembed import SparseTextEmbedding  # slow to import, and only this stage needs it

    deduped_dir = output_dir / DEDUPED_SUBDIR
    parquet_files = list_parquet_files(deduped_dir, "run the transform and dedupe stages first.")
    checkpoint_path = deduped_dir / f"_ingest_checkpoint_{collection}.json"
    rejects_path = deduped_dir / f"_ingest_rejects_{collection}.jsonl"
    if recreate:
        checkpoint_path.unlink(missing_ok=True)
        rejects_path.unlink(missing_ok=True)
    done_files = set(read_json(checkpoint_path, default={"done_parts": []})["done_parts"])

    log.info("Assigning point IDs over %d parts", len(parquet_files))
    ids_per_file = build_point_ids(parquet_files)
    total_rows = sum(len(ids) for ids in ids_per_file.values())

    client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY") or None, timeout=120)
    create_or_validate_collection(client, collection, recreate)
    totals = Counter()

    with rejects_path.open("a") as rejects_file:
        loader = QdrantLoader(client, collection, SparseTextEmbedding("Qdrant/bm25"), VertexEmbedder(),
                              rejects_file, batch_size)
        for number, parquet_file in enumerate(parquet_files, 1):
            progress = f"[{number}/{len(parquet_files)}] {parquet_file.name}"
            if parquet_file.name in done_files:
                log.info("%s already ingested, skipping", progress)
                continue
            started = time.time()
            stats = loader.load_file(parquet_file, ids_per_file[parquet_file.name])
            done_files.add(parquet_file.name)
            write_json(checkpoint_path, {"collection": collection, "done_parts": sorted(done_files)})
            totals.update(stats)
            log.info("%s: %d upserted, %d generated, %d rejected in %.1fs", progress, stats["upserted"],
                     stats["embedding_generated"], stats["rejected"], time.time() - started)

    log.info("This run: %s", dict(totals))
    verify_point_count(client, collection, total_rows, rejects_path)


def build_point_ids(parquet_files: list[Path]) -> dict[str, list[str]]:
    """The point ID of each row, per file; exit if a path is empty or repeats (run dedupe first)."""
    seen_paths = set()
    ids_per_file = {}
    for parquet_file in parquet_files:
        paths = pq.read_table(parquet_file, columns=["path"]).column("path").to_pylist()
        ids = []
        for row, path in enumerate(paths):
            path = (path or "").strip()
            if not path:
                raise SystemExit(f"{parquet_file.name} row {row}: empty path, cannot build a point ID")
            if path in seen_paths:
                raise SystemExit(f"{parquet_file.name} row {row}: path repeats ({path}); run the dedupe stage first.")
            seen_paths.add(path)
            ids.append(make_point_id(path))
        ids_per_file[parquet_file.name] = ids
    return ids_per_file


def make_point_id(path: str) -> str:
    """Stable point ID for a path, so reloading a row overwrites its point instead of adding one."""
    return str(uuid.uuid5(POINT_ID_NAMESPACE, path))


def create_or_validate_collection(client: QdrantClient, name: str, recreate: bool) -> None:
    """Create the collection (deleting it first with recreate) or check its vector setup; then add payload indexes."""
    if recreate and client.collection_exists(name):
        log.info("Deleting existing collection %s", name)
        client.delete_collection(name)

    if client.collection_exists(name):
        validate_vector_config(client, name)
        log.info("Collection %s exists; continuing", name)
    else:
        log.info("Creating collection %s (dense %d cosine on disk, HNSW graph in RAM; sparse BM25/IDF)",
                 name, EMBEDDING_DIM)
        client.create_collection(
            name,
            vectors_config={"dense": models.VectorParams(
                size=EMBEDDING_DIM, distance=models.Distance.COSINE, on_disk=True,
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, on_disk=False))},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            on_disk_payload=True,
        )

    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(name, field, schema)


def validate_vector_config(client: QdrantClient, name: str) -> None:
    """Exit if an existing collection lacks the dense and sparse vectors this script writes."""
    params = client.get_collection(name).config.params
    dense = params.vectors.get("dense") if isinstance(params.vectors, dict) else None
    has_sparse = "sparse" in (params.sparse_vectors or {})
    if dense is None or dense.size != EMBEDDING_DIM or not has_sparse:
        raise SystemExit(f"Collection {name} exists with a different vector setup; "
                         f"use --recreate or another --collection name.")


@dataclass
class QdrantLoader:
    """Loads de-duplicated Parquet files into one Qdrant collection."""
    client: QdrantClient
    collection: str
    sparse_model: SparseTextEmbedding
    embedder: VertexEmbedder
    rejects_file: TextIO
    batch_size: int

    def load_file(self, parquet_file: Path, point_ids: list[str]) -> Counter:
        """Upsert one file in batches; write rows that cannot be loaded to the rejects file; return counts."""
        stats = Counter()
        first_row = 0
        for batch in pq.ParquetFile(parquet_file).iter_batches(batch_size=self.batch_size):
            rows = batch.to_pylist()
            batch_ids = point_ids[first_row:first_row + len(rows)]

            dense = prepare_dense_vectors(rows, self.embedder)
            for i, reason in dense.rejected.items():
                self._write_reject(parquet_file, first_row + i, rows[i]["path"], batch_ids[i], reason)

            points = build_points(rows, batch_ids, dense.vectors, self.sparse_model)
            if points:
                call_with_retry(lambda: self.client.upsert(self.collection, points, wait=True), "Qdrant upsert")

            stats["upserted"] += len(points)
            stats["embedding_generated"] += dense.generated
            stats["rejected"] += len(dense.rejected)
            first_row += len(rows)
        self.rejects_file.flush()
        return stats

    def _write_reject(self, parquet_file: Path, row: int, path: str, point_id: str, reason: str) -> None:
        reject = {"part": parquet_file.name, "row": row, "path": path, "point_id": point_id, "reason": reason}
        self.rejects_file.write(json.dumps(reject) + "\n")


@dataclass
class DenseVectors:
    """Dense vectors for one batch of rows."""
    vectors: list[list[float] | None]  # None for a rejected row
    rejected: dict[int, str]           # row index in the batch -> why it cannot be loaded
    generated: int                     # how many were made with Vertex AI


def prepare_dense_vectors(rows: list[dict], embedder: VertexEmbedder) -> DenseVectors:
    """Use each row's stored embedding; generate one from content only where it is missing."""
    vectors = []
    rejected = {}
    to_generate = []
    for i, row in enumerate(rows):
        embedding = row["embedding"] or []
        has_content = bool((row["content"] or "").strip())
        if len(embedding) == EMBEDDING_DIM:
            vectors.append(embedding)
            continue
        vectors.append(None)
        if not embedding and has_content:
            to_generate.append(i)
        elif not embedding:
            rejected[i] = "no embedding and no content"
        else:
            rejected[i] = f"embedding has {len(embedding)} values, expected {EMBEDDING_DIM}"

    if to_generate:
        generated = embedder.embed([rows[i]["content"] for i in to_generate])
        for i, vector in zip(to_generate, generated):
            if len(vector) != EMBEDDING_DIM:
                raise SystemExit(f"Vertex returned {len(vector)} values, expected {EMBEDDING_DIM}")
            vectors[i] = vector
    return DenseVectors(vectors, rejected, generated=len(to_generate))


class VertexEmbedder:
    """Makes embeddings with EMBED_MODEL. Connects on first use, so Vertex AI is used only if one is missing."""

    def __init__(self):
        self._client = None
        self._config = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches; if a batch fails (e.g. over the token limit), embed its texts one by one."""
        if self._client is None:
            self._connect()
        vectors = []
        for batch in batched(texts, VERTEX_BATCH_SIZE):
            try:
                vectors += call_with_retry(lambda: self._request_embeddings(list(batch)), "Vertex embedding",
                                           attempts=3)
            except Exception as error:  # noqa: BLE001
                if len(batch) == 1:
                    raise
                log.warning("Batch embedding failed (%s); embedding %d texts one by one", error, len(batch))
                for text in batch:
                    vectors += call_with_retry(lambda: self._request_embeddings([text]), "Vertex embedding")
        return vectors

    def _connect(self) -> None:
        from google import genai
        from google.genai import types

        self._client = genai.Client(vertexai=True, project=os.environ["GCP_PROJECT"],
                                    location=os.getenv("GCP_LOCATION", "us-central1"))
        if EMBED_TASK_TYPE:
            self._config = types.EmbedContentConfig(task_type=EMBED_TASK_TYPE)
        log.info("Connected to Vertex AI for %s (task type: %s)", EMBED_MODEL, EMBED_TASK_TYPE or "none")

    def _request_embeddings(self, texts: list[str]) -> list[list[float]]:
        response = self._client.models.embed_content(model=EMBED_MODEL, contents=texts, config=self._config)
        return [embedding.values for embedding in response.embeddings]


def build_points(rows: list[dict], ids: list[str], dense_vectors: list, sparse_model) -> list[models.PointStruct]:
    """Qdrant points for the rows that have a dense vector, with their BM25 vector and payload."""
    loadable = [i for i, vector in enumerate(dense_vectors) if vector is not None]
    sparse_vectors = sparse_model.embed([build_bm25_text(rows[i]) for i in loadable])
    points = []
    for i, sparse in zip(loadable, sparse_vectors):
        vector = {"dense": dense_vectors[i]}
        if len(sparse.indices):  # text with no indexable words has no sparse vector
            vector["sparse"] = models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist())
        points.append(models.PointStruct(id=ids[i], vector=vector, payload=build_payload(rows[i])))
    return points


def build_bm25_text(row: dict) -> str:
    """Text for BM25: name, content, then competency theme and sub-theme names.

    Area names (Domain / Functional / Behavioural) are left out: they are generic words
    that would match unrelated questions.
    """
    competencies = (row.get("competency_themes") or []) + (row.get("competency_subthemes") or [])
    parts = [(row.get("name") or "").strip(), row.get("content") or "", "; ".join(competencies)]
    return "\n".join(part for part in parts if part)


def build_payload(row: dict) -> dict:
    """Every column except embedding; dates as ISO-8601 UTC text, competencies as a list of objects."""
    payload = {}
    for column, value in row.items():
        if column == "embedding":
            continue
        if isinstance(value, datetime):
            value = value.astimezone(timezone.utc).isoformat()
        elif column == "competencies" and value:
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass  # keep the raw text
        payload[column] = value
    return payload


def verify_point_count(client: QdrantClient, collection: str, total_rows: int, rejects_path: Path) -> None:
    """Warn if the collection does not hold exactly one point per row that was not rejected."""
    rejected = rejects_path.read_text().count("\n")
    expected = total_rows - rejected
    actual = client.count(collection, exact=True).count
    log.info("Rows in Parquet: %d | rejected (all runs): %d | expected points: %d | points in %s: %d",
             total_rows, rejected, expected, collection, actual)
    if actual == expected:
        log.info("Ingestion complete and point count matches.")
    else:
        log.warning("Point count differs from expected by %d; check the log and %s",
                    actual - expected, rejects_path.name)


# ==================================================================================================
# SHARED HELPERS
#    Small utilities used by more than one stage.
# ==================================================================================================

def setup_logging(output_dir: Path) -> None:
    """Log to stdout and to <output_dir>/qdrant_data_ingest.log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(output_dir / "qdrant_data_ingest.log")):
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def list_parquet_files(folder: Path, hint: str) -> list[Path]:
    """The Parquet files in folder, sorted by name; exit with `hint` if there are none."""
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise SystemExit(f"No Parquet files in {folder}; {hint}")
    return files


def read_json(path: Path, default):
    """The JSON stored at path, or default if the file does not exist."""
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path: Path, data) -> None:
    """Write data as indented JSON, atomically."""
    with atomic_write_path(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True))


@contextmanager
def atomic_write_path(path: Path):
    """Yield a temporary path; move it to `path` only if the block succeeds, so no half-written files."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def call_with_retry(action, description: str, attempts: int = 5, base_delay_seconds: float = 2.0):
    """Return action(). On failure wait 2s, 4s, 8s, ... and try again; re-raise after the last attempt."""
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - network and SDK errors vary by library
            if attempt == attempts:
                raise
            delay = base_delay_seconds * 2 ** (attempt - 1)
            log.warning("%s failed (attempt %d/%d): %s; retrying in %.0fs",
                        description, attempt, attempts, error, delay)
            time.sleep(delay)


# ==================================================================================================
# COMMAND LINE
#    Parse the arguments and run the chosen stage(s).
# ==================================================================================================

def main() -> None:
    """Parse the command line and run the chosen stage(s)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["transform", "dedupe", "ingest", "all"])
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="Folder with the .avro files")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Folder for Parquet files, reports and logs")
    parser.add_argument("--collection", default=COLLECTION, help="Qdrant collection name")
    parser.add_argument("--batch-size", type=int, default=QDRANT_BATCH_SIZE, help="Points per Qdrant upsert")
    parser.add_argument("--force", action="store_true", help="Re-transform files already transformed")
    parser.add_argument("--recreate", action="store_true", help="Drop the collection and start over")
    parser.add_argument("--set-gap-minutes", type=float, default=SET_GAP_MINUTES,
                        help="Dated rows of a resource further apart than this belong to different sets")
    args = parser.parse_args()

    setup_logging(args.output_dir)
    if args.stage in ("transform", "all"):
        run_transform(args.input_dir, args.output_dir, args.force)
    if args.stage in ("dedupe", "all"):
        run_dedupe(args.output_dir, args.set_gap_minutes)
    if args.stage in ("ingest", "all"):
        run_ingest(args.output_dir, args.collection, args.recreate, args.batch_size)


if __name__ == "__main__":
    main()
