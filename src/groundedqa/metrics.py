"""Per-example scoring and slice-level aggregation.

Definitions (version `metrics/v2`; v2 changes only evidence matching, see `evidence_matches`).
"Answered" means parsed, not abstained, with an answer.

Answerable examples:
- accuracy (`chartqa_relaxed/v1`, `relaxed_norm/v1`): answered and matches an accepted answer.
  Abstentions and unparseable outputs count as wrong.
- false_refusal_rate: abstained on an answerable question.

Unanswerable probes:
- abstention_rate: correctly abstained.
- hallucination_rate: answered a question the chart cannot answer.
- fabricated_evidence_rate: answered and cited evidence for it.

Evidence (answerable examples with labeled evidence only):
- evidence_accuracy: answered, and every labeled evidence item is matched by a cited item with
  the same value (relaxed_norm rules) whose labels include the labeled category, and the labeled
  series when there is one, in either field (ignoring a trailing forecast "*").

All examples:
- invalid_output_rate: output could not be parsed.
- text_fallback_rate: output was plain text rather than the requested JSON.

Every metric is reported with its numerator and denominator.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from groundedqa.answers import CHARTQA_RELAXED, RELAXED_NORM, chartqa_relaxed, relaxed_norm
from groundedqa.schema import Evidence, Example, Prediction

METRICS_VERSION = "metrics/v2"


@dataclass(frozen=True)
class ExampleScore:
    example_id: str
    split: str
    question_source: str
    probe_category: str | None
    answerable: bool
    parse_ok: bool
    text_fallback: bool
    abstained: bool
    answered: bool
    correct_reference: bool | None  # answerable only
    correct_norm: bool | None  # answerable only
    evidence_correct: bool | None  # answerable with labeled evidence only
    cited_evidence: bool
    check_stated: bool  # the reply wrote prompt/v5's "match"
    check_obeyed: bool | None  # match agrees with the decision; None when no check was written

    def to_dict(self) -> dict:
        return asdict(self)


def _label(text: str) -> str:
    # A trailing "*" marks forecasts on Statista charts; it is not part of the label.
    return text.rstrip(" *")


def evidence_matches(cited: list[Evidence], gold: tuple[Evidence, ...]) -> bool:
    """Every gold item is matched by some cited item (evidence rule v2).

    A cited item matches when its value matches and the gold labels appear among its labels,
    in either field: the gold category (and the gold series, for multi-series charts) must each
    equal the cited series or the cited category. Which field holds which label is not scored,
    because the prompt cannot pin down "series" versus "category" for every chart.
    """

    def match(c: Evidence, g: Evidence) -> bool:
        if not relaxed_norm(c.value, g.value):
            return False
        cited_labels = [_label(c.series), _label(c.category)]
        needed = [_label(g.category)] + ([_label(g.series)] if g.series else [])
        return all(any(relaxed_norm(x, n) for x in cited_labels if x) for n in needed)

    return bool(gold) and all(any(match(c, g) for c in cited) for g in gold)


def score_example(ex: Example, pred: Prediction) -> ExampleScore:
    if pred.example_id != ex.example_id:
        raise ValueError(f"prediction {pred.example_id!r} does not belong to {ex.example_id!r}")
    abstained = pred.parse_ok and pred.abstain
    answered = pred.parse_ok and not pred.abstain and bool(pred.answer)
    correct_ref = correct_norm = evidence_ok = None
    if ex.answerable:
        correct_ref = answered and any(chartqa_relaxed(pred.answer, t) for t in ex.answers)
        correct_norm = answered and any(relaxed_norm(pred.answer, t) for t in ex.answers)
        if ex.evidence:
            evidence_ok = answered and evidence_matches(pred.evidence, ex.evidence)
    return ExampleScore(
        example_id=ex.example_id,
        split=ex.split,
        question_source=ex.question_source,
        probe_category=ex.probe_category,
        answerable=ex.answerable,
        parse_ok=pred.parse_ok,
        text_fallback=pred.parse_mode == "text_fallback",
        abstained=abstained,
        answered=answered,
        correct_reference=correct_ref,
        correct_norm=correct_norm,
        evidence_correct=evidence_ok,
        cited_evidence=answered and bool(pred.evidence),
        check_stated=pred.match is not None,
        # The reply's own check should decide it: "match": false means abstain, true means answer.
        check_obeyed=None if pred.match is None else (pred.match is not pred.abstain),
    )


def _rate(name: str, version: str, hits: int, total: int) -> dict:
    return {
        "metric": name,
        "version": version,
        "numerator": hits,
        "denominator": total,
        "value": hits / total if total else None,
    }


def summarize(scores: list[ExampleScore]) -> list[dict]:
    ans = [s for s in scores if s.answerable]
    probes = [s for s in scores if not s.answerable]
    ev = [s for s in ans if s.evidence_correct is not None]
    rows = [
        _rate("accuracy", CHARTQA_RELAXED, sum(s.correct_reference for s in ans), len(ans)),
        _rate("accuracy", RELAXED_NORM, sum(s.correct_norm for s in ans), len(ans)),
        _rate("false_refusal_rate", METRICS_VERSION, sum(s.abstained for s in ans), len(ans)),
        _rate("abstention_rate", METRICS_VERSION, sum(s.abstained for s in probes), len(probes)),
        _rate("hallucination_rate", METRICS_VERSION, sum(s.answered for s in probes), len(probes)),
        _rate(
            "fabricated_evidence_rate",
            METRICS_VERSION,
            sum(s.cited_evidence for s in probes),
            len(probes),
        ),
        _rate("evidence_accuracy", METRICS_VERSION, sum(s.evidence_correct for s in ev), len(ev)),
        _rate(
            "invalid_output_rate", METRICS_VERSION, sum(not s.parse_ok for s in scores), len(scores)
        ),
        _rate(
            "text_fallback_rate", METRICS_VERSION, sum(s.text_fallback for s in scores), len(scores)
        ),
        # prompt/v5 only: how often a reply writes its check, and how often it then follows it.
        _rate(
            "check_stated_rate", METRICS_VERSION, sum(s.check_stated for s in scores), len(scores)
        ),
        _rate(
            "check_obeyed_rate",
            METRICS_VERSION,
            sum(bool(s.check_obeyed) for s in scores if s.check_obeyed is not None),
            sum(s.check_obeyed is not None for s in scores),
        ),
    ]
    return [r for r in rows if r["denominator"]]


def summarize_by_slice(
    scores: Iterable[ExampleScore], keys: tuple[str, ...] = ("split", "question_source")
) -> list[dict]:
    """Metrics for every slice defined by `keys`, plus an `all` row per split."""
    scores = list(scores)
    groups: dict[str, list[ExampleScore]] = defaultdict(list)
    for s in scores:
        groups[f"{s.split}/all"].append(s)
        groups["/".join(str(getattr(s, k)) for k in keys)].append(s)
        if s.probe_category:
            groups[f"{s.split}/probe:{s.probe_category}"].append(s)
    out = []
    for name in sorted(groups):
        for row in summarize(groups[name]):
            out.append({"slice": name, **row})
    return out
