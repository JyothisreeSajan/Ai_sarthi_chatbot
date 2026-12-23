"""Excel report for tests/test_rag_eval.py: a "Details" sheet (one row per question) and a "Summary" sheet.

The evaluation looks at how the LLM classifies a message (search or not, contentType, search_flag), what search
query it writes, and how it responds. build_workbook() only formats data it is given, so it can be run on its
own with saved rows.
"""
from __future__ import annotations

import json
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
GOOD, FAIR = 0.80, 0.60   # a rate or mean score >= GOOD is "Good", >= FAIR is "Fair", below is "Poor"
PASS_LEVEL = 0.70         # a question "passes" a RAGAS metric at or above this score

DETAIL_COLUMNS = [
    # (column, width)
    ("id", 6), ("case", 22), ("category", 26), ("question", 46), ("profile", 11), ("history_turns", 8),
    ("profile_shown_to_llm", 34),
    ("status", 9), ("classification_status", 14), ("query_status", 10), ("response_status", 10), ("failed_checks", 56),
    ("expected_search", 10), ("actual_search", 10), ("expected_search_flag", 10), ("actual_search_flag", 10),
    ("expected_content_type", 12), ("actual_content_type", 12),
    ("search_query", 40), ("answer", 70), ("outcome", 12), ("answer_chars", 9),
    ("chunks_retrieved", 10), ("chunk_names", 44), ("artifact_urls", 44), ("top_similarity", 10), ("links_removed", 10),
    ("total_ms", 10), ("llm_ms", 10), ("retrieve_ms", 10),
    ("faithfulness", 12), ("context_relevance", 12), ("answer_relevance", 12), ("evaluation_note", 40),
    ("checks", 24),
]
STATUS_COLUMNS = ("status", "classification_status", "query_status", "response_status")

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


def _of(part: int, whole: int) -> str:
    """"37 / 40 (93%)" """
    return f"{part} / {whole} ({part / whole:.0%})" if whole else f"{part} / {whole}"


def _parse_checks(cell) -> list[tuple[str, str, bool]]:
    """The "checks" column holds a JSON list of [area, name, passed]."""
    return [(a, n, bool(ok)) for a, n, ok in json.loads(cell)] if isinstance(cell, str) and cell else []


# ---------------------------------------------------------------------------------------------------------
# Summary content: a list of sections, each a title plus a table (header row + rows).
# ---------------------------------------------------------------------------------------------------------
def _summary_sections(df: pd.DataFrame, meta: dict) -> list[tuple[str, list[str], list[list]]]:
    df = df.reset_index(drop=True)
    checks = [_parse_checks(c) for c in df["checks"]]
    n = len(df)
    sections: list[tuple[str, list[str], list[list]]] = []

    def check_of(i: int, name: str) -> bool | None:
        """True / False when check `name` applied to row i, None when it did not."""
        found = [ok for _, nm, ok in checks[i] if nm == name]
        return all(found) if found else None

    def area_counts(idx: list[int], column: str) -> tuple[int, int]:
        """(passed, applicable) of an area-status column ("PASS" / "FAIL" / "N/A") over the rows idx."""
        values = [df.at[i, column] for i in idx]
        return sum(v == "PASS" for v in values), sum(v in ("PASS", "FAIL") for v in values)

    everything = list(range(n))
    answered = df[df["outcome"] == "answered"]
    searched_n = int(df["actual_search"].astype(bool).sum())

    # --- run info ---
    sections.append(("Run", ["Item", "Value"], [[k, v] for k, v in meta.items()]))

    # --- overall verdict ---
    means = {m: (round(float(_num(answered[m]).mean()), 3) if len(_num(answered[m])) else None) for m in METRICS}
    scored = [v for v in means.values() if v is not None]
    overall = round(sum(scored) / len(scored), 3) if scored else None
    passed_all = int((df["status"] == "PASS").sum())
    cls_p, cls_n = area_counts(everything, "classification_status")
    qry_p, qry_n = area_counts(everything, "query_status")
    rsp_p, rsp_n = area_counts(everything, "response_status")
    personal = [i for i in everything if str(df.at[i, "case"]).split(" ")[0] in ("4", "6")]
    per_p = sum(df.at[i, "status"] == "PASS" for i in personal)
    leak = [check_of(i, "profile_not_leaked") for i in everything] + [check_of(i, "profile_kept_out_of_query") for i in everything]
    leak = [x for x in leak if x is not None]
    rows = [
        ["Cases where every check passed", _of(passed_all, n), rating(_pct(passed_all, n))],
        ["Classification: searched or not, search_flag, contentType", _of(cls_p, cls_n), rating(_pct(cls_p, cls_n))],
        ["Search query: kept as written, follow-up rewritten, profile used only when asked",
         _of(qry_p, qry_n), rating(_pct(qry_p, qry_n))],
        ["Response: what it says, language, links, format", _of(rsp_p, rsp_n), rating(_pct(rsp_p, rsp_n))],
        ["Personalised cases (decisions 4 Own details and 6 Suggestions for themselves)",
         _of(per_p, len(personal)), rating(_pct(per_p, len(personal)))],
        ["Profile not leaked (first name never; other details only when the user asked about themselves)",
         _of(sum(leak), len(leak)), rating(_pct(sum(leak), len(leak)))],
        ["RAGAS overall (mean of the 3 metrics, searched questions that were answered)", overall, rating(overall)],
    ]
    rows += [[METRIC_LABELS[m], means[m], rating(means[m])] for m in METRICS]
    sections.append((f"Verdict (Good >= {GOOD:.0%} or {GOOD}, Fair >= {FAIR:.0%} or {FAIR}, otherwise Poor)",
                     ["Measure", "Value", "Rating"], rows))

    # --- how the LLM classifies, by decision ---
    decisions = list(dict.fromkeys(df["case"]))
    rows = []
    for d in decisions:
        idx = [i for i in everything if df.at[i, "case"] == d]

        def count(name: str) -> str:
            hits = [check_of(i, name) for i in idx if check_of(i, name) is not None]
            return _of(sum(hits), len(hits))
        p, a = area_counts(idx, "classification_status")
        rows.append([d, len(idx), count("search_decision"), count("search_flag"), count("content_type"),
                     p, _pct(p, a)])
    p, a = cls_p, cls_n
    rows.append(["ALL DECISIONS", n, "", "", "", p, _pct(p, a)])
    sections.append(("How the LLM classifies: by decision in the system prompt (search or not, search_flag, contentType)",
                     ["Decision expected", "Questions", "Search decision right", "search_flag right",
                      "contentType right", "Classification passed", "Pass rate"], rows))

    # --- search query and response, by decision ---
    rows = []
    for d in decisions:
        idx = [i for i in everything if df.at[i, "case"] == d]
        qp, qa = area_counts(idx, "query_status")
        rp, ra = area_counts(idx, "response_status")
        rows.append([d, len(idx), f"{qp} / {qa}" if qa else "n/a", _pct(qp, qa), f"{rp} / {ra}", _pct(rp, ra)])
    sections.append(("How the LLM searches and responds: by decision",
                     ["Decision expected", "Questions", "Query checks passed", "Query pass rate",
                      "Response checks passed", "Response pass rate"], rows))

    # --- personalised behaviour ---
    rows = []
    for cat in dict.fromkeys(df.loc[personal, "category"]):
        idx = [i for i in personal if df.at[i, "category"] == cat]
        ok = sum(df.at[i, "status"] == "PASS" for i in idx)
        rows.append([cat, len(idx), ok, _pct(ok, len(idx))])
    rows.append(["ALL PERSONALISED", len(personal), per_p, _pct(per_p, len(personal))])
    sections.append(("Personalised behaviour (user profile): every check of the case passed",
                     ["Category", "Questions", "Passed", "Pass rate"], rows))

    # --- every check type ---
    tally: dict[tuple[str, str], list[int]] = {}
    for cs in checks:
        for area, name, ok in cs:
            t = tally.setdefault((area, name), [0, 0])
            t[0] += 1
            t[1] += ok
    order = {"classification": 0, "query": 1, "response": 2}
    rows = [[area, name, applied, passed, _pct(passed, applied)]
            for (area, name), (applied, passed) in sorted(tally.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1]))]
    sections.append(("Checks by type", ["Area", "Check", "Applied", "Passed", "Pass rate"], rows))

    # --- search outcome ---
    errors = df[df["outcome"] == "error"]
    search_err = df[df["outcome"] == "search_error"]
    cant = df[df["category"] == "not in knowledge base"]
    cant_ok = sum(check_of(i, "says") is True for i in cant.index)
    rows = [
        ["Questions where the LLM searched", searched_n, _pct(searched_n, n)],
        ["Searched and answered", len(answered), _pct(len(answered), searched_n)],
        ["Search failed (Qdrant / embedding)", len(search_err), _pct(len(search_err), searched_n)],
        ["Errors (the LLM call raised)", len(errors), _pct(len(errors), n)],
        ["Questions the knowledge base can't answer, correctly declined", _of(cant_ok, len(cant)), ""],
        ["Answers where a link was removed as unsupported", int((answered["links_removed"].fillna(0) > 0).sum()),
         _pct(int((answered["links_removed"].fillna(0) > 0).sum()), len(answered))],
        ["Average chunks retrieved", round(float(_num(answered["chunks_retrieved"]).mean()), 2) if len(answered) else None, ""],
    ]
    sections.append(("Searched questions: outcome", ["Measure", "Count / value", "Share"], rows))

    # --- RAGAS metrics ---
    rows = []
    for m in METRICS:
        s = _num(answered[m])
        rows.append([METRIC_LABELS[m], len(s), round(float(s.mean()), 3) if len(s) else None,
                     round(float(s.median()), 3) if len(s) else None, round(float(s.min()), 3) if len(s) else None,
                     _quantile(s, 0.25), _pct(int((s >= PASS_LEVEL).sum()), len(s)),
                     rating(float(s.mean())) if len(s) else "n/a"])
    sections.append(("RAGAS metrics (LLM as judge), searched questions that were answered",
                     ["Metric", "Scored", "Mean", "Median", "Min", "25th pct", f"Share >= {PASS_LEVEL}", "Rating"], rows))

    # --- metrics by group ---
    rows = []
    for cat in dict.fromkeys(answered["category"]):
        grp = answered[answered["category"] == cat]
        rows.append([cat, len(grp)] + [round(float(_num(grp[m]).mean()), 3) if len(_num(grp[m])) else None for m in METRICS])
    sections.append(("Searched questions by group (mean scores)",
                     ["Group", "Answered"] + [METRIC_LABELS[m] for m in METRICS], rows))

    # --- latency ---
    rows = []
    for label, frame, col in (("Searched: total", answered, "total_ms"), ("Searched: LLM time (total - search)", answered, "llm_ms"),
                              ("Searched: retrieval (embed + Qdrant)", answered, "retrieve_ms"),
                              ("Not searched: total (LLM only)", df[df["outcome"] == "no_search"], "total_ms")):
        s = _num(frame[col])
        rows.append([label, len(s), round(float(s.mean()), 0) if len(s) else None, round(float(s.median()), 0) if len(s) else None,
                     round(float(s.quantile(0.95)), 0) if len(s) else None, round(float(s.max()), 0) if len(s) else None])
    sections.append(("Latency in ms (questions ran one at a time)", ["Step", "Questions", "Mean", "Median", "95th pct", "Max"], rows))

    # --- failures ---
    failed = df[df["status"] == "FAIL"]
    rows = [[f"{r['id']} | {r['case']}", r["question"], r["failed_checks"]] for _, r in failed.iterrows()]
    sections.append((f"Questions with a failed check ({len(failed)} of {n})", ["ID | decision expected", "Question", "What failed"],
                     rows or [["", "none", ""]]))

    # --- weakest answers ---
    scored_rows = answered.copy()
    scored_rows["_mean"] = scored_rows[list(METRICS)].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    worst = scored_rows.dropna(subset=["_mean"]).nsmallest(5, "_mean")
    rows = [[r["id"], r["category"], r["question"]] + [r[m] for m in METRICS] for _, r in worst.iterrows()]
    sections.append(("Lowest-scoring answered questions (RAGAS)", ["ID", "Group", "Question"] + [METRIC_LABELS[m] for m in METRICS],
                     rows or [["", "", "no scored questions"]]))

    # --- notes ---
    notes = [
        ["Every question goes straight to the LLM call (rule-based small-talk and route detection are not part of this run). "
         "The user profile and earlier turns are given by the test, so each case is repeatable."],
        ["Classification: the decision of the system prompt (Step 2) is read from what the LLM did: did it call "
         "search_courses, which contentType it asked for, and the search_flag it returned (true only for out of scope)."],
        ["Query: the search query the LLM wrote. A complete question must be searched as written; a follow-up must be rewritten "
         "from the conversation; profile details go in only when the user asks about themselves (never the ministry/state or the name)."],
        ["Response: rule checks on the reply (what it must say, what it must not say, language, links, JSON format, no internal "
         "terms, profile not leaked). The expectations come from rag/prompts.py: a FAIL is the model not following a rule, or a rule "
         "that is ambiguous."],
        ["Faithfulness / context relevance / answer relevance are RAGAS scores (LLM as judge) for searched questions that were answered. "
         "The judge is given the same sources as the model: the retrieved chunks, plus the profile (personalised questions) and the "
         "earlier turns (follow-ups). A question the knowledge base cannot answer is checked for a decline, not scored."],
        ["The judge is an LLM and the answer model is an LLM, so results vary a little between runs. Compare runs by decision and "
         "check type, not by a single question."],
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
        for column in STATUS_COLUMNS:
            col = get_column_letter(names.index(column) + 1)
            ws.conditional_formatting.add(f"{col}2:{col}{last}", CellIsRule(operator="equal", formula=['"PASS"'], fill=_GREEN))
            ws.conditional_formatting.add(f"{col}2:{col}{last}", CellIsRule(operator="equal", formula=['"FAIL"'], fill=_RED))
        for m in METRICS:
            col = get_column_letter(names.index(m) + 1)
            ws.conditional_formatting.add(f"{col}2:{col}{last}", ColorScaleRule(
                start_type="num", start_value=0, start_color="F8696B",
                mid_type="num", mid_value=0.6, mid_color="FFEB84",
                end_type="num", end_value=1, end_color="63BE7B"))
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions


def _is_share(header: str) -> bool:
    return header in {"Share", "Pass rate"} or header.endswith("pass rate") or header.startswith("Share >=")


def _write_summary(ws, sections: list[tuple[str, list[str], list[list]]]) -> None:
    ws["A1"] = "LLM behaviour evaluation: summary"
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
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 and _is_share(header[c - 1]):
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
