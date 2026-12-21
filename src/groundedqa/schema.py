"""Canonical records for examples and predictions.

Every dataset is converted to `Example` rows and every model output to `Prediction` rows, so that
evaluation, training and serving share one contract. Records are plain dataclasses serialized to
JSONL.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Self

SCHEMA_VERSION = "1"

SPLITS = ("train", "val", "test")
QUESTION_SOURCES = ("human", "machine", "generated")


@dataclass(frozen=True)
class Evidence:
    """One chart value the answer relies on: a series, a category and the value read there."""

    series: str
    category: str
    value: str

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        return cls(series=str(d["series"]), category=str(d["category"]), value=str(d["value"]))


@dataclass(frozen=True)
class Example:
    """One question about one image, with its accepted answers and (optional) evidence."""

    example_id: str
    dataset: str
    dataset_revision: str
    source_id: str  # chart or document ID; splits and leakage checks group by this
    image_path: str  # relative to the dataset root
    image_sha256: str
    split: str
    question: str
    answers: tuple[str, ...]  # accepted answers; empty when not answerable
    answerable: bool
    question_source: str  # human | machine | generated
    probe_category: str | None = None  # e.g. "absent_series" for counterfactual probes
    parent_id: str | None = None  # the answerable example a probe was derived from
    evidence: tuple[Evidence, ...] = ()
    evidence_method: str | None = None  # how evidence was labeled; None means not scorable
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        problems = validate_example(self)
        if problems:
            raise ValueError(f"invalid example {self.example_id!r}: {'; '.join(problems)}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["answers"] = list(self.answers)
        d["evidence"] = [asdict(e) for e in self.evidence]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        d = dict(d)
        d["answers"] = tuple(str(a) for a in d.get("answers", ()))
        d["evidence"] = tuple(Evidence.from_dict(e) for e in d.get("evidence", ()))
        return cls(**d)


# Unanswerable questions written directly for a chart rather than derived from an answerable one
# (ChartQAPro's are written by its authors; the others by this project).
WRITTEN_PROBES = {"varied_heldout", "chartqapro_unanswerable"}


def validate_example(ex: Example) -> list[str]:
    problems = []
    if ex.split not in SPLITS:
        problems.append(f"split must be one of {SPLITS}, got {ex.split!r}")
    if ex.question_source not in QUESTION_SOURCES:
        problems.append(f"question_source must be one of {QUESTION_SOURCES}")
    if not ex.question.strip():
        problems.append("question is empty")
    if ex.answerable and not ex.answers:
        problems.append("answerable example has no accepted answers")
    if any(not a.strip() for a in ex.answers):
        problems.append("an accepted answer is empty")
    if not ex.answerable and ex.answers:
        problems.append("unanswerable example must not list answers")
    if not ex.answerable and ex.evidence:
        problems.append("unanswerable example must have empty evidence")
    if ex.evidence and not ex.evidence_method:
        problems.append("evidence is present but evidence_method is not set")
    if ex.probe_category is not None and ex.parent_id is None:
        if ex.probe_category not in WRITTEN_PROBES:
            problems.append("probe has no parent_id")
    if len(ex.image_sha256) != 64:
        problems.append("image_sha256 must be a 64-character hex digest")
    return problems


@dataclass
class Prediction:
    """A model output for one example: raw text plus the parsed structured fields."""

    example_id: str
    run_id: str
    raw_text: str
    parse_ok: bool
    parse_mode: str | None = None  # json | text_fallback | none
    answer: str | None = None
    abstain: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    confidence: float | None = None  # stays None unless a measured source exists
    match: bool | None = None  # prompt/v5's own check, when the reply states one
    error: str | None = None
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence"] = [asdict(e) for e in self.evidence]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        d = dict(d)
        d["evidence"] = [Evidence.from_dict(e) for e in d.get("evidence", ())]
        return cls(**d)


def write_jsonl(path: str | Path, records: Iterable[Example | Prediction]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def read_examples(path: str | Path) -> Iterator[Example]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Example.from_dict(json.loads(line))
