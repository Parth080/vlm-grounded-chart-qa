"""Counterfactual probes: questions about things a chart does not contain (`probes/v1`).

Each probe is made from an answerable single-value lookup question (its parent) by replacing
the row it asks about with one that is absent from the chart, keeping every other word:

- absent_year: the year is replaced by a year outside the chart's range, at least 3 years past
  the latest or before the earliest year shown, so the answer cannot be read or estimated.
- absent_country: the country is replaced by another country.

A replacement is used only if it appears nowhere in the chart's text: table header and cells,
title, axis labels, legend and series names. Choices are deterministic per parent ID.

Because a probe differs from its parent only in the swapped term, wording alone cannot tell
an answerable question from an unanswerable one.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

from groundedqa.answers import is_year
from groundedqa.schema import Example

VERSION = "probes/v1"
MIN_YEAR_GAP = 3

# Countries common in ChartQA charts. Used both to recognize a country category and as the pool
# of replacements.
COUNTRIES = (
    "Afghanistan", "Albania", "Algeria", "Argentina", "Armenia", "Australia", "Austria",
    "Azerbaijan", "Bangladesh", "Belarus", "Belgium", "Bolivia", "Brazil", "Bulgaria", "Cambodia",
    "Cameroon", "Canada", "Chile", "China", "Colombia", "Costa Rica", "Croatia", "Cuba", "Cyprus",
    "Czechia", "Denmark", "Ecuador", "Egypt", "Estonia", "Ethiopia", "Finland", "France", "Georgia",
    "Germany", "Ghana", "Greece", "Guatemala", "Honduras", "Hungary", "Iceland", "India",
    "Indonesia", "Iran", "Iraq", "Ireland", "Israel", "Italy", "Jamaica", "Japan", "Jordan",
    "Kazakhstan", "Kenya", "Latvia", "Lebanon", "Lithuania", "Luxembourg", "Madagascar",
    "Malaysia", "Mali", "Malta", "Mexico", "Mongolia", "Morocco", "Mozambique", "Nepal",
    "Netherlands", "New Zealand", "Nicaragua", "Niger", "Nigeria", "Norway", "Pakistan", "Panama",
    "Paraguay", "Peru", "Philippines", "Poland", "Portugal", "Qatar", "Romania", "Russia",
    "Rwanda", "Saudi Arabia", "Senegal", "Serbia", "Singapore", "Slovakia", "Slovenia",
    "South Africa", "South Korea", "Spain", "Sri Lanka", "Sudan", "Sweden", "Switzerland",
    "Tanzania", "Thailand", "Tunisia", "Turkey", "Uganda", "Ukraine", "United Kingdom",
    "United States", "Uruguay", "Uzbekistan", "Venezuela", "Vietnam", "Yemen", "Zambia",
    "Zimbabwe",
)  # fmt: skip


def _words(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def _strings(obj, skip=("colors", "type")) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() if k not in skip for s in _strings(v, skip)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v, skip)]
    return []


def chart_words(header: list[str], rows: list[list[str]], annotation: dict | None) -> str:
    """All text a chart shows, as normalized words for whole-word absence checks."""
    parts = list(header) + [c for r in rows for c in r] + _strings(annotation or {})
    return _words(" ".join(parts))


def load_annotation(path: str | Path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def _swap(question: str, old: str, new: str) -> str | None:
    pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(old) + r"(?![A-Za-z0-9])", re.I)
    swapped, n = pattern.subn(new, question)
    return swapped if n else None


def _absent(term: str, words: str) -> bool:
    """True if `term` does not occur as whole words in the chart text."""
    return _words(term) not in words


def make_probe(parent: Example, words: str) -> Example | None:
    """Build one probe from an evidence-labeled parent, or None if no safe swap exists."""
    if not parent.answerable or len(parent.evidence) != 1:
        return None
    category = parent.evidence[0].category.rstrip(" *")
    seed = _seed(parent.example_id)

    if is_year(category):
        kind = "absent_year"
        shown = [int(y) for y in re.findall(r"(?<!\d)(1[89]\d\d|20\d\d|2100)(?!\d)", words)]
        lo, hi = min(shown), max(shown)
        later = [hi + MIN_YEAR_GAP + k for k in range(6)]
        earlier = [lo - MIN_YEAR_GAP - k for k in range(6)]
        pick = [str(y) for y in later + earlier if 1800 <= y <= 2100 and _absent(str(y), words)]
    elif category.lower() in {c.lower() for c in COUNTRIES}:
        kind = "absent_country"
        pick = [c for c in COUNTRIES if c.lower() != category.lower() and _absent(c, words)]
    else:
        return None
    if not pick:
        return None

    new_term = pick[seed % len(pick)]
    question = _swap(parent.question, category, new_term)
    if question is None or question == parent.question:
        return None
    return replace(
        parent,
        example_id=f"{parent.example_id}-p",
        question=question,
        answers=(),
        answerable=False,
        question_source="generated",
        probe_category=kind,
        parent_id=parent.example_id,
        evidence=(),
        evidence_method=None,
    )
