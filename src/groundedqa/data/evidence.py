"""Evidence labels for ChartQA questions that read a single value (rule `single_cell_lookup/v1`).

A question gets an evidence label only when all of these hold:
1. The chart comes from a source whose data table is the original data (Statista, OWID, OECD).
   Pew tables were extracted by machine and contain errors, so Pew charts are not labeled.
2. The answer is a number that equals exactly one cell of the table.
3. That cell's row label appears in the question as whole words.
4. If the table has more than one value column, that column's header also appears in the
   question; the header becomes the evidence series. Single-series charts use an empty series,
   so the series is not scored.

Everything else (comparisons, sums, counts, text answers) stays unlabeled and is excluded from
evidence accuracy.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from groundedqa.answers import parse_number
from groundedqa.schema import Evidence

METHOD = "single_cell_lookup/v1"
TRUSTED_FAMILIES = frozenset({"statista", "owid", "oecd"})


def chart_family(source_id: str) -> str:
    """Publisher family from the ChartQA file-name convention."""
    stem = source_id.split(":", 1)[-1]
    if re.fullmatch(r"\d{14}", stem):  # checked before Pew: also all digits
        return "owid"
    if re.fullmatch(r"\d{1,6}", stem):
        return "pew"
    if stem.startswith(("two_col", "multi_col")):
        return "statista"
    if stem.upper().startswith("OECD"):
        return "oecd"
    return "unknown"


def _words(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def _mentions(question_words: str, phrase: str) -> bool:
    w = _words(phrase).strip()
    return bool(w) and f" {w} " in question_words


def read_raw_table(path: str | Path) -> tuple[list[str], list[list[str]]]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not rows:
        return [], []
    return [h.strip() for h in rows[0]], [[c.strip() for c in r] for r in rows[1:]]


def single_cell_evidence(
    question: str, answer: str, header: list[str], rows: list[list[str]], family: str
) -> tuple[Evidence, ...] | None:
    """Evidence for a single-value lookup, or None when the rule does not apply."""
    if family not in TRUSTED_FAMILIES:
        return None
    target = parse_number(answer)
    if target is None:
        return None
    matches = [
        (r, c)
        for r, row in enumerate(rows)
        for c in range(1, min(len(row), len(header)))
        if (v := parse_number(row[c])) is not None and v == target
    ]
    if len(matches) != 1:
        return None
    r, c = matches[0]
    q = _words(question)
    if not rows[r] or not _mentions(q, rows[r][0]):
        return None
    multi_series = len(header) > 2
    if multi_series and not _mentions(q, header[c]):
        return None
    return (Evidence(header[c] if multi_series else "", rows[r][0], rows[r][c]),)
