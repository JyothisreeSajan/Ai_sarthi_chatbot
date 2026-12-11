"""Excel report for tests/test_rag_eval.py: a "Details" sheet (one row per question) and a "Summary" sheet.

build_workbook() only formats data it is given, so it can be run on its own with saved rows.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

METRICS = ("faithfulness", "context_relevance", "answer_relevance")
METRIC_LABELS = {
    "faithfulness": "Faithfulness (groundedness)",
    "context_relevance": "Context relevance",
    "answer_relevance": "Answer relevance",
}
GOOD, FAIR = 0.80, 0.60   # mean score >= GOOD is "Good", >= FAIR is "Fair", below is "Poor"
PASS_LEVEL = 0.70         # a question "passes" a metric at or above this score

DETAIL_COLUMNS = [
    # (column, width)
    ("id", 6), ("category", 20), ("question", 46), ("expected_path", 14), ("actual_path", 14),
    ("assertion_status", 12), ("assertion_message", 40),
    ("search_flag", 11), ("rewritten_query", 28), ("filters_requested", 22), ("filters_applied", 22),
    ("answer", 70), ("is_fallback", 10), ("expect_no_answer", 12), ("answer_chars", 10),
    ("chunks_retrieved", 10), ("chunk_names", 44), ("artifact_urls", 44), ("top_similarity", 10),
    ("links_removed", 10),
    ("total_ms", 10), ("intent_ms", 9), ("route_ms", 9), ("search_decision_ms", 12), ("retrieve_ms", 10),
    ("generate_ms", 10), ("prompt_chars", 10),
    ("faithfulness", 12), ("context_relevance", 12), ("answer_relevance", 12), ("evaluation_note", 40),
]

_HEADER_FILL = PatternFill("solid", fgColor="1F3864")
_SECTION_FILL = PatternFill("solid", fgColor="D9E2F3")
_GREEN = PatternFill("solid", fgColor="C6EFCE")
_AMBER = PatternFill("solid", fgColor="FFEB9C")
_RED = PatternFill("solid", fgColor="FFC7CE")
_THIN = Side(style="thin", color="BFBFBF")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)


def rating(score: float | None) -> str:
    if score is None:
        return "n/a"
    return "Good" if score >= GOOD else "Fair" if score >= FAIR else "Poor"


def _rating_fill(label: str) -> PatternFill | None:
    return {"Good": _GREEN, "Fair": _AMBER, "Poor": _RED}.get(label)


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def _pct(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def _quantile(values: pd.Series, q: float) -> float | None:
    return round(float(values.quantile(q)), 3) if len(values) else None


# ---------------------------------------------------------------------------------------------------------
# Summary content: a list of sections, each a title plus a table (header row + rows).
# ---------------------------------------------------------------------------------------------------------
def _summary_sections(df: pd.DataFrame, meta: dict) -> list[tuple[str, list[str], list[list]]]:
    content = df[df["expected_path"] == "content"]
    answered = content[(content["actual_path"] == "answered") & (~content["is_fallback"].astype(bool))]
    fallback = content[content["is_fallback"].astype(bool)]
    default = df[df["expected_path"] != "content"]
    sections: list[tuple[str, list[str], list[list]]] = []

    # --- run info ---
    sections.append(("Run", ["Item", "Value"], [[k, v] for k, v in meta.items()]))

    # --- overall verdict ---
    means = {m: (round(float(_num(answered[m]).mean()), 3) if len(_num(answered[m])) else None) for m in METRICS}
    scored = [v for v in means.values() if v is not None]
    overall = round(sum(scored) / len(scored), 3) if scored else None
    default_pass = int((default["assertion_status"] == "PASS").sum())
    rows = [["Overall RAG quality (mean of the 3 metrics, answered content questions)", overall, rating(overall)]]
    rows += [[METRIC_LABELS[m], means[m], rating(means[m])] for m in METRICS]
    rows.append(["Default-question assertions passed", f"{default_pass} / {len(default)}",
                 "Good" if default_pass == len(default) else "Poor"])
    rows.append(["Content questions answered (not a fallback or error)", f"{len(answered)} / {len(content)}",
                 rating(_pct(len(answered), len(content)))])
    sections.append((f"Verdict (Good >= {GOOD}, Fair >= {FAIR}, otherwise Poor)", ["Measure", "Value", "Rating"], rows))

    # --- default questions ---
    rows = []
    for cat, grp in default.groupby("category", sort=False):
        passed = int((grp["assertion_status"] == "PASS").sum())
        rows.append([cat, grp["expected_path"].iloc[0], len(grp), passed, _pct(passed, len(grp))])
    rows.append(["ALL DEFAULT QUESTIONS", "", len(default), default_pass, _pct(default_pass, len(default))])
    sections.append(("Default questions (assert statements)", ["Category", "Path", "Questions", "Passed", "Pass rate"], rows))

    # --- content outcome ---
    errors = content[content["actual_path"] == "error"]
    refused_ok = content[content["expect_no_answer"].astype(bool)]
    refused_ok_n = int(refused_ok["is_fallback"].astype(bool).sum())
    rows = [
        ["Content questions", len(content), ""],
        ["Answered", len(answered), _pct(len(answered), len(content))],
        ["Fallback reply (\"couldn't fetch the information\")", len(fallback), _pct(len(fallback), len(content))],
        ["Errors", len(errors), _pct(len(errors), len(content))],
        ["Questions the knowledge base can't answer, correctly declined", f"{refused_ok_n} / {len(refused_ok)}", ""],
        ["Answers where a link was removed as unsupported", int((answered["links_removed"].fillna(0) > 0).sum()),
         _pct(int((answered["links_removed"].fillna(0) > 0).sum()), len(answered))],
        ["Questions where a language filter was requested but not applied",
         int(content.apply(lambda r: "language" in str(r["filters_requested"]) and "language" not in str(r["filters_applied"]),
                           axis=1).sum()), ""],
        ["Average chunks retrieved", round(float(_num(content["chunks_retrieved"]).mean()), 2) if len(content) else None, ""],
    ]
    sections.append(("Content questions: outcome", ["Measure", "Count / value", "Share"], rows))

    # --- RAGAS metrics ---
    rows = []
    for m in METRICS:
        s = _num(answered[m])
        rows.append([METRIC_LABELS[m], len(s), round(float(s.mean()), 3) if len(s) else None,
                     round(float(s.median()), 3) if len(s) else None, round(float(s.min()), 3) if len(s) else None,
                     _quantile(s, 0.25), _pct(int((s >= PASS_LEVEL).sum()), len(s)),
                     rating(float(s.mean())) if len(s) else "n/a"])
    sections.append(("RAGAS metrics (LLM as judge), answered content questions",
                     ["Metric", "Scored", "Mean", "Median", "Min", "25th pct", f"Share >= {PASS_LEVEL}", "Rating"], rows))

    # --- metrics by group ---
    rows = []
    for cat, grp in content.groupby("category", sort=False):
        ans = grp[(grp["actual_path"] == "answered") & (~grp["is_fallback"].astype(bool))]
        rows.append([cat, len(grp), len(ans)] +
                    [round(float(_num(ans[m]).mean()), 3) if len(_num(ans[m])) else None for m in METRICS])
    sections.append(("Content questions by group (mean scores of answered questions)",
                     ["Group", "Questions", "Answered"] + [METRIC_LABELS[m] for m in METRICS], rows))

    # --- latency ---
    rows = []
    for col, label in (("total_ms", "Total"), ("search_decision_ms", "Search decision (LLM)"),
                       ("retrieve_ms", "Retrieval"), ("generate_ms", "Answer generation (LLM)")):
        s = _num(content[col])
        rows.append([label, round(float(s.mean()), 0) if len(s) else None, round(float(s.median()), 0) if len(s) else None,
                     _quantile(s, 0.95) and round(_quantile(s, 0.95)), round(float(s.max()), 0) if len(s) else None])
    d = _num(default[default["expected_path"].isin(["intent", "route"])]["total_ms"])
    rows.append(["Default replies without an LLM (intent / route)", round(float(d.mean()), 1) if len(d) else None,
                 round(float(d.median()), 1) if len(d) else None, None, round(float(d.max()), 1) if len(d) else None])
    sections.append(("Latency in ms (content questions; questions ran one at a time)",
                     ["Step", "Mean", "Median", "95th pct", "Max"], rows))

    # --- weakest questions ---
    scored_rows = answered.copy()
    scored_rows["_mean"] = scored_rows[list(METRICS)].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    worst = scored_rows.dropna(subset=["_mean"]).nsmallest(5, "_mean")
    rows = [[r["id"], r["category"], r["question"]] + [r[m] for m in METRICS] for _, r in worst.iterrows()]
    sections.append(("Lowest-scoring answered questions", ["ID", "Group", "Question"] + [METRIC_LABELS[m] for m in METRICS],
                     rows or [["", "", "no scored questions"]]))

    # --- notes ---
    notes = [
        ["Faithfulness: share of claims in the answer supported by the retrieved context (RAGAS Faithfulness)."],
        ["Context relevance: how relevant the retrieved chunks are to the question, no reference answer needed "
         "(RAGAS ContextRelevance, 0-1)."],
        ["Answer relevance: how well the answer addresses the question (RAGAS ResponseRelevancy). Vertex returns one "
         "generation per call, so it uses one generated question per answer, which makes it noisier."],
        ["Fallback replies and errors are not scored (a refusal has nothing to be faithful to) and are counted above."],
        ["The judge is an LLM, so scores vary a little between runs. Compare runs by group and mean, not by single scores."],
        ["Contexts given to the judge are built exactly as the answer prompt sees them (metadata line + chunk text)."],
    ]
    sections.append(("How to read this", ["Note"], notes))
    return sections


# ---------------------------------------------------------------------------------------------------------
# Workbook
# ---------------------------------------------------------------------------------------------------------
def build_workbook(rows: list[dict], meta: dict, path: Path) -> Path:
    df = pd.DataFrame(rows).reindex(columns=[c for c, _ in DETAIL_COLUMNS])
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Details", index=False)
        _format_details(writer.book["Details"], df)
        summary = writer.book.create_sheet("Summary")
        _write_summary(summary, _summary_sections(df, meta))
    return path


def _format_details(ws, df: pd.DataFrame) -> None:
    for idx, (name, width) in enumerate(DETAIL_COLUMNS, start=1):
        cell = ws.cell(row=1, column=idx)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = _HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(idx)].width = width
    ws.row_dimensions[1].height = 32
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    last = ws.max_row
    names = [c for c, _ in DETAIL_COLUMNS]
    if last >= 2:
        status = get_column_letter(names.index("assertion_status") + 1)
        ws.conditional_formatting.add(f"{status}2:{status}{last}", CellIsRule(operator="equal", formula=['"PASS"'], fill=_GREEN))
        ws.conditional_formatting.add(f"{status}2:{status}{last}", CellIsRule(operator="equal", formula=['"FAIL"'], fill=_RED))
        for m in METRICS:
            col = get_column_letter(names.index(m) + 1)
            ws.conditional_formatting.add(f"{col}2:{col}{last}", ColorScaleRule(
                start_type="num", start_value=0, start_color="F8696B",
                mid_type="num", mid_value=0.6, mid_color="FFEB84",
                end_type="num", end_value=1, end_color="63BE7B"))
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = ws.dimensions


def _write_summary(ws, sections: list[tuple[str, list[str], list[list]]]) -> None:
    ws["A1"] = "RAG application evaluation: summary"
    ws["A1"].font = Font(bold=True, size=14)
    row = 3
    widest = [0] * 10
    for title, header, body in sections:
        ws.cell(row=row, column=1, value=title).font = Font(bold=True, size=12)
        for c in range(1, max(len(header), 2) + 1):
            ws.cell(row=row, column=c).fill = _SECTION_FILL
        row += 1
        for c, h in enumerate(header, start=1):
            cell = ws.cell(row=row, column=c, value=h)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = _HEADER_FILL
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            cell.border = _BORDER
        row += 1
        for values in body:
            for c, v in enumerate(values, start=1):
                v = None if (isinstance(v, float) and pd.isna(v)) else v
                cell = ws.cell(row=row, column=c, value=v)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                cell.border = _BORDER
                if isinstance(v, float) and 0 <= v <= 1 and header[c - 1] in {"Share", "Pass rate"} or \
                        (isinstance(v, float) and header[c - 1].startswith("Share >=")):
                    cell.number_format = "0.0%"
                if isinstance(v, str) and (fill := _rating_fill(v)) and header[c - 1] == "Rating":
                    cell.fill = fill
                widest[c - 1] = max(widest[c - 1], min(len(str(v)) if v is not None else 0, 70))
            row += 1
        row += 1
    for c, w in enumerate(widest, start=1):
        ws.column_dimensions[get_column_letter(c)].width = max(14, min(w + 2, 70))
    ws.column_dimensions["A"].width = 62
    ws.sheet_view.showGridLines = False


def default_report_path(directory: Path) -> Path:
    return directory / f"rag_eval_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
