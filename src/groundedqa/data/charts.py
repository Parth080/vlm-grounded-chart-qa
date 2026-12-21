"""What a chart visibly shows, as a short description, and chart-swap probes.

Chart descriptions (`chart_summary/v1`) are the "chart" field of prompt/v4 replies: the model
first states what the chart shows, then answers or abstains. They use only text visible on the
chart image:
- the measure: the y-axis label on Statista charts (they carry no title; the subject, such as a
  company name, is usually not on the image), otherwise the title;
- the categories: a year range, or the first labels and how many there are;
- the series: legend entries, when there are several.

Chart-swap probes (`chart_swap`, probes/v4) keep a real question word for word and pair it with
a different chart of the same publisher whose measure label is similar and whose categories are
of the same kind (years or labels), but which does not contain the category the answer is read
from. The same question is answerable on its own chart and not on the look-alike, so only the
chart can decide; wording cannot.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from groundedqa.schema import Example

SUMMARY_VERSION = "chart_summary/v1"
YEAR_LABEL = re.compile(r"^(?:fy\s*)?((?:19|20)\d\d)(?:\s*/\s*\d{2,4})?\s*\**$", re.IGNORECASE)
SHORT_YEAR = re.compile(r"^[\u2019']\s*(\d\d)\s*\**$")  # Statista's '20 for 2020
_PLACEHOLDER = re.compile(r"^(characteristic|unnamed)\b", re.IGNORECASE)  # not a real label
MAX_SUMMARY = 200  # characters; the longest descriptions are long Pew titles
_STOP = {"in", "of", "the", "and", "a", "an", "to", "for", "by", "on", "at", "per", "as", "from"}


def _clean(text: str, limit: int = 120) -> str:
    text = re.sub(r"\s+", " ", text or "").strip().rstrip("*").strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _general(annotation: dict | None) -> dict:
    return (annotation or {}).get("general_figure_info") or {}


def measure_label(header: Sequence[str], annotation: dict | None, family: str) -> str:
    """The y-axis label (Statista) or title (other publishers), as printed on the chart."""
    g = _general(annotation)
    if family == "statista":
        label = (g.get("y_axis") or {}).get("label") or {}
        text = label.get("text") if isinstance(label, dict) else None
        if text and not _PLACEHOLDER.match(text):
            return _clean(text)
        if len(header) == 2 and not _PLACEHOLDER.match(header[1]):
            return _clean(header[1])
        return ""
    title = g.get("title") or {}
    return _clean(title.get("text", "") if isinstance(title, dict) else "")


def category_labels(rows: Sequence[Sequence[str]], annotation: dict | None, family: str) -> list:
    """Row labels. Pew tables were extracted by machine, so Pew uses the axis labels instead."""
    if family == "pew":
        labels = ((_general(annotation).get("x_axis") or {}).get("major_labels") or {}).get(
            "values"
        )
        if labels:
            return [_clean(str(v), 40) for v in labels]
    return [_clean(r[0], 40) for r in rows if r and r[0].strip()]


def series_labels(header: Sequence[str], annotation: dict | None, family: str) -> list:
    if family == "pew":
        items = (_general(annotation).get("legend") or {}).get("items") or []
        return [_clean((i.get("label") or {}).get("text", ""), 40) for i in items if i]
    return [_clean(h, 40) for h in header[1:]] if len(header) > 2 else []


def _year(label: str) -> int | None:
    m = YEAR_LABEL.match(label)
    if m:
        return int(m.group(1))
    m = SHORT_YEAR.match(label)
    if m:
        yy = int(m.group(1))
        return 2000 + yy if yy < 50 else 1900 + yy
    return None


def is_year_axis(labels: Sequence[str]) -> bool:
    return len(labels) >= 2 and all(_year(x) is not None for x in labels)


def _list(labels: Sequence[str]) -> str:
    labels = [x for x in labels if x]
    if len(labels) <= 4:
        return ", ".join(labels)
    return ", ".join(labels[:3]) + f", ... ({len(labels)} in all)"


def describe(
    header: Sequence[str], rows: Sequence[Sequence[str]], annotation: dict | None, family: str
) -> str:
    """One line: measure or title; years or categories; series."""
    parts = []
    measure = measure_label(header, annotation, family)
    if measure:
        parts.append(measure)
    cats = category_labels(rows, annotation, family)
    if is_year_axis(cats):
        parts.append(_year_range(cats))
    elif cats:
        parts.append(_list(cats))
    series = series_labels(header, annotation, family)
    if is_year_axis(series):  # years as table columns (common on OECD and OWID charts)
        parts.append(_year_range(series))
    elif len(series) > 1:
        parts.append("series: " + _list(series))
    return _clean("; ".join(parts), MAX_SUMMARY)


def _year_range(labels: Sequence[str]) -> str:
    """A range only when every year in it is shown; otherwise the years, or a flagged range."""
    years = sorted({_year(x) for x in labels})
    if len(years) == 1:
        return str(years[0])
    if years[-1] - years[0] + 1 == len(years):
        return f"{years[0]}-{years[-1]}"
    if len(years) <= 6:
        return ", ".join(map(str, years))
    return f"{years[0]}-{years[-1]} ({len(years)} years, not every year)"


def load_summaries(path) -> dict[str, str]:
    """Chart descriptions by chart ID, from data/charts/chart_summaries.jsonl."""
    import json
    from pathlib import Path

    with Path(path).open(encoding="utf-8") as f:
        return {row["source_id"]: row["summary"] for row in map(json.loads, f)}


@dataclass(frozen=True)
class ChartInfo:
    """What chart-swap matching needs to know about one chart."""

    source_id: str
    split: str
    family: str
    image_path: str
    image_sha256: str
    words: str  # every word the chart shows (probes.chart_words)
    measure_words: frozenset
    year_axis: bool


def measure_words(label: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", label.lower()) if w not in _STOP)


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)


def _words(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.lower()).strip() + " "


def _prefix(words: frozenset, rank: dict[str, tuple], t: float) -> list[str]:
    """The rarest |x| - ceil(t|x|) + 1 words (words missing from `rank` count as rarest)."""
    ordered = sorted(words, key=lambda w: rank.get(w, (0, w)))
    keep = len(ordered) - math.ceil(t * len(ordered)) + 1
    return ordered[:keep]


def make_chart_swaps(
    parents: Iterable[Example],
    charts: dict[str, ChartInfo],
    min_similarity: float = 0.5,
    max_uses: int = 3,
) -> list[Example]:
    """A chart-swap probe for each evidence-labeled parent that has a valid look-alike chart.

    The look-alike is in the same split and from the same publisher, has the same kind of
    categories (years or labels), a measure label with word overlap (Jaccard) of at least
    `min_similarity`, and does not show the parent's evidence category anywhere in its text. For
    a label category (not a year), none of its words of three or more letters may appear either,
    so a paraphrase ("Internet banking" for "Used the internet for banking") cannot slip through.
    The most similar chart wins (ties broken by a hash); each chart serves at most `max_uses`
    probes, so a few generic charts do not dominate.
    """
    groups: dict[tuple, list[ChartInfo]] = {}
    for c in charts.values():
        if c.measure_words:
            groups.setdefault((c.split, c.family, c.year_axis), []).append(c)
    # Prefix filtering (exact for Jaccard >= t): order words by rarity within the group; two
    # sets with Jaccard >= t share a word among the first |x| - ceil(t|x|) + 1 words of each.
    index: dict[tuple, dict[str, list[ChartInfo]]] = {}
    order: dict[tuple, dict[str, tuple]] = {}
    for key, members in groups.items():
        df: dict[str, int] = {}
        for c in members:
            for w in c.measure_words:
                df[w] = df.get(w, 0) + 1
        order[key] = {w: (n, w) for w, n in df.items()}
        idx: dict[str, list[ChartInfo]] = {}
        for c in members:
            for w in _prefix(c.measure_words, order[key], min_similarity):
                idx.setdefault(w, []).append(c)
        index[key] = idx
    uses: dict[str, int] = {}
    out = []
    for p in sorted(parents, key=lambda e: e.example_id):
        if not p.answerable or len(p.evidence) != 1 or p.source_id not in charts:
            continue
        a = charts[p.source_id]
        category = p.evidence[0].category.rstrip(" *")
        term = _words(category)
        if term.strip() == "" or term not in _words(p.question):
            continue  # the question must name the category it reads
        content = [w for w in term.split() if len(w) >= 3 and w not in _STOP]
        best, best_key = None, None
        key = (a.split, a.family, a.year_axis)
        if key not in index:
            continue
        rank = order[key]
        seen: dict[str, ChartInfo] = {}
        for w in _prefix(a.measure_words, rank, min_similarity):
            for b in index[key].get(w, []):
                seen[b.source_id] = b
        for b in seen.values():
            if b.source_id == a.source_id or uses.get(b.source_id, 0) >= max_uses:
                continue
            sim = _jaccard(a.measure_words, b.measure_words)
            if sim < min_similarity or term in b.words:
                continue
            if not a.year_axis and any(f" {w} " in b.words for w in content):
                continue  # a label category: none of its words may appear (paraphrases)
            rank_key = (sim, -_seed(p.example_id + b.source_id))
            if best_key is None or rank_key > best_key:
                best, best_key = b, rank_key
        if best is None:
            continue
        uses[best.source_id] = uses.get(best.source_id, 0) + 1
        out.append(
            replace(
                p,
                example_id=f"{p.example_id}-pw",
                source_id=best.source_id,
                image_path=best.image_path,
                image_sha256=best.image_sha256,
                answers=(),
                answerable=False,
                question_source="generated",
                probe_category="chart_swap",
                parent_id=p.example_id,
                evidence=(),
                evidence_method=None,
            )
        )
    return out
