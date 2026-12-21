"""Check texts for prompt/v5 replies: what a question needs and what its chart has.

A prompt/v5 reply starts with `"needs"` (the information the question asks for), `"chart_has"`
(what the chart shows) and `"match"` (whether they agree; always the example's answerability, so
training never shows a check that disagrees with the decision). `chart_has` is the chart's
description (`chart_summary/v1`, built from text printed on the chart), followed for some
questions by a short clause relating the chart to the question: what it lacks ("no split by
gender") or, for answerable questions whose evidence is not visible in the description, the cell
the answer is read from ("shows Female, 2015").

Stored one row per example in data/checks/checks.jsonl: {"example_id", "needs", "chart_has"}.
"""

from __future__ import annotations

import json
from pathlib import Path

CHECK_VERSION = "check/v1"
MAX_NEEDS = 120  # characters
MAX_CHART_HAS = 260


def chart_has(summary: str, clause: str = "") -> str:
    clause = clause.strip().rstrip(".")
    return f"{summary}; {clause}" if clause else summary


def validate(row: dict) -> list[str]:
    problems = []
    needs, has = row.get("needs", ""), row.get("chart_has", "")
    if not needs.strip() or len(needs) > MAX_NEEDS:
        problems.append(f"needs is empty or longer than {MAX_NEEDS} characters")
    if not has.strip() or len(has) > MAX_CHART_HAS:
        problems.append(f"chart_has is empty or longer than {MAX_CHART_HAS} characters")
    if '"' in needs or '"' in has or "\n" in needs + has:
        problems.append("quotes or newlines in check text")
    return problems


def load_checks(path: str | Path) -> dict[str, dict]:
    """Check texts by example ID; raises on a malformed or duplicate row."""
    out: dict[str, dict] = {}
    with Path(path).open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if problems := validate(row):
                raise ValueError(f"{row.get('example_id')}: {'; '.join(problems)}")
            if row["example_id"] in out:
                raise ValueError(f"duplicate check for {row['example_id']}")
            out[row["example_id"]] = {"needs": row["needs"], "chart_has": row["chart_has"]}
    return out
