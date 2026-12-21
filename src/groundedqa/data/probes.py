"""Counterfactual probes: questions about things a chart does not contain (`probes/v3`).

Each probe is made from an answerable single-value lookup question (its parent) by replacing
the row it asks about with one that is absent from the chart, keeping every other word:

- absent_year: the year is replaced by a year outside the chart's range, at least 3 years past
  the latest or before the earliest year shown, so the answer cannot be read or estimated.
- absent_country: the country is replaced by another country.

Added in v2 (v1 probes are unchanged, so earlier results on them stay valid):

- absent_granularity: on a chart of yearly values, the year is replaced by a month, quarter or
  half of that year ("in 2019" -> "in March 2019"). The chart shows no sub-year values.
- absent_metric: the measure the question asks for is replaced by a different measure of the
  same family ("revenue" -> "net income", "exports" -> "imports"). In v2 it was held out of
  training; v3 also generates it for training.

Added in v3:

- absent_currency: the currency the question names is replaced by another currency the chart
  does not show ("in U.S. dollars" -> "in euros"); without an exchange rate on the chart the
  value cannot be read. Generated for validation and test only, as the held-out type.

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

VERSION = "probes/v4"  # v4 adds chart_swap probes (groundedqa.data.charts)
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


MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
SUB_YEAR = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|q[1-4]|quarter|quarters|half|h[12]"
    r"|month|monthly|week|weekly)\b"
)


_TIME_WORDS = {"in", "for", "by", "of", "during", "until", "since", "from", "to", "at", "as"}


def make_granularity_probe(parent: Example, words: str, row_labels: list[str]) -> Example | None:
    """Ask for a month, quarter or half of a year on a chart that shows only yearly values."""
    if not parent.answerable or len(parent.evidence) != 1:
        return None
    year = parent.evidence[0].category.rstrip(" *")
    labels = [label.rstrip(" *") for label in row_labels if label.strip()]
    if not is_year(year) or not labels or not all(is_year(x) for x in labels):
        return None
    if SUB_YEAR.search(words):
        return None
    options = [f"{m} {year}" for m in MONTHS]
    options += [f"the {n} quarter of {year}" for n in ("first", "second", "third", "fourth")]
    options += [f"the {n} half of {year}" for n in ("first", "second")]
    # Only where the year is a time ("in 2019"), not part of a name ("the 2019 season").
    m = re.search(r"(\w+)\W+" + re.escape(year) + r"(?!\d)", parent.question)
    if m is None or m.group(1).lower() not in _TIME_WORDS:
        return None
    new_term = options[_seed(parent.example_id + "/granularity") % len(options)]
    question = _swap(parent.question, year, new_term)
    if question is None:
        return None
    return _probe(parent, question, "absent_granularity", "-pg")


# Measure swaps within a family; a question naming exactly one of these measures, shown on the
# chart, gets a sibling measure that appears nowhere on the chart. Only families whose members
# substitute cleanly in a sentence are used: population, deaths, GDP and production swaps produced
# nonsense such as "births caused by starvation" and were dropped.
METRIC_FAMILIES = (
    ("revenue", "net income", "operating income", "profit", "EBITDA"),
    ("sales", "profit", "net income", "operating income"),
    ("net income", "revenue", "operating income", "EBITDA"),
    ("profit", "revenue", "EBITDA", "operating costs"),
    ("exports", "imports"),
    ("imports", "exports"),
    ("unemployment rate", "employment rate", "labor force participation rate"),
)
# A measure word with one of these qualifiers before it, or as part of a compound, is skipped.
_QUALIFIERS = {"net", "gross", "operating", "annual", "to"}
_COMPOUNDS = {"value", "volume", "volumes", "values", "per", "to", "growth"}
_METRIC_WORDS = sorted({f[0] for f in METRIC_FAMILIES}, key=len, reverse=True)
_METRIC_RE = re.compile(r"\b(" + "|".join(re.escape(m) for m in _METRIC_WORDS) + r")s?\b", re.I)


def make_metric_probe(parent: Example, words: str) -> Example | None:
    """Ask for a different measure of the same family than the one the chart shows."""
    if not parent.answerable or len(parent.evidence) != 1:
        return None
    found = {m.group(1).lower() for m in _METRIC_RE.finditer(parent.question)}
    if len(found) != 1:
        return None
    measure = found.pop()
    if _absent(measure, words):  # the asked measure must be what the chart shows
        return None
    family = next(f for f in METRIC_FAMILIES if f[0].lower() == measure)
    pick = [m for m in family[1:] if _absent(m, words)]
    if not pick:
        return None
    new = pick[_seed(parent.example_id + "/metric") % len(pick)]
    match = _METRIC_RE.search(parent.question)
    before = parent.question[: match.start()].lower().split()[-1:] or [""]
    after = parent.question[match.end() :].lower().split()[:1] or [""]
    if before[0] in _QUALIFIERS or after[0].strip("?,.") in _COMPOUNDS:
        return None  # "net revenue", "sales value", "GDP per capita": a swap would read oddly
    if match.start() == 0 and not new.isupper():
        new = new[0].upper() + new[1:]
    question = parent.question[: match.start()] + new + parent.question[match.end() :]
    return _probe(parent, question, "absent_metric", "-pm")


def _probe(parent: Example, question: str, kind: str, suffix: str) -> Example | None:
    if question == parent.question:
        return None
    return replace(
        parent,
        example_id=f"{parent.example_id}{suffix}",
        question=question,
        answers=(),
        answerable=False,
        question_source="generated",
        probe_category=kind,
        parent_id=parent.example_id,
        evidence=(),
        evidence_method=None,
    )


# Currency phrases as they appear in questions, longest first, with replacements to offer.
CURRENCIES = (
    ("u.s. dollars", ("euros", "British pounds", "Japanese yen")),
    ("us dollars", ("euros", "British pounds", "Japanese yen")),
    ("canadian dollars", ("U.S. dollars", "euros")),
    ("australian dollars", ("U.S. dollars", "euros")),
    ("british pounds", ("euros", "U.S. dollars")),
    ("swiss francs", ("euros", "U.S. dollars")),
    ("japanese yen", ("U.S. dollars", "euros")),
    ("indian rupees", ("U.S. dollars", "euros")),
    ("dollars", ("euros", "British pounds", "Japanese yen")),
    ("euros", ("U.S. dollars", "British pounds")),
    ("yen", ("U.S. dollars", "euros")),
    ("rupees", ("U.S. dollars", "euros")),
)
_CURRENCY_RE = re.compile(
    r"\b(" + "|".join(re.escape(c) for c, _ in CURRENCIES).replace(r"\.", r"\.?") + r")\b", re.I
)


def make_currency_probe(parent: Example, words: str) -> Example | None:
    """Ask for the value in a currency the chart does not show (no exchange rate is given)."""
    if not parent.answerable or len(parent.evidence) != 1:
        return None
    matches = list(_CURRENCY_RE.finditer(parent.question))
    if len(matches) != 1:
        return None
    m = matches[0]
    found = m.group(1).lower()
    key = next(
        (c for c, _ in CURRENCIES if re.fullmatch(re.escape(c).replace(r"\.", r"\.?"), found)), None
    )
    if key is None:
        return None
    shown = "dollar" if "dollar" in key else key.split()[-1].rstrip("s")
    if shown not in words:  # the chart must show the currency the question names
        return None
    options = [r for r in dict(CURRENCIES)[key] if _absent(r, words)]
    if not options:
        return None
    new = options[_seed(parent.example_id + "/currency") % len(options)]
    question = parent.question[: m.start()] + new + parent.question[m.end() :]
    return _probe(parent, question, "absent_currency", "-pc")
