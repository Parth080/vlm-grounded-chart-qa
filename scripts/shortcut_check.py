"""Shortcut check: how much of each probe type can be spotted from the question text alone.

    uv sync --extra analysis
    uv run python scripts/shortcut_check.py [--runs RUN_DIR ...]

scikit-learn and scipy are in the optional `analysis` extra: only this diagnostic needs them, so
training and evaluation install without them.

A text-only classifier (TF-IDF over words and characters, logistic regression) never sees the
chart. It is trained on the train split to tell probes from real questions, using the probe types
a given SFT mix trained on. Its threshold is set on val so that 2% of real val questions are
flagged. On test it reports, per probe type, the share it flags: a high share means the type can
be detected from wording, so a model's score on it says little about reading the chart.

With --runs, each evaluation run is scored on two test slices that separate reading the chart
from using wording:
- real questions the text classifier flags (they look like probes): a model that reads the chart
  should still answer them;
- probes the text classifier does not flag (they look like real questions): a model that reads
  the chart should still abstain.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from groundedqa.inference import load_split
from groundedqa.runs import Run
from groundedqa.schema import Example

MIXES = {
    "sft-full": ("absent_year", "absent_country", "absent_granularity"),
    "sft-v2": ("absent_year", "absent_country", "absent_granularity", "absent_metric"),
}
REAL_FLAG_RATE = 0.02


class TextOnly:
    def __init__(self, train: list[Example]) -> None:
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True
        )
        q = [e.question for e in train]
        x = hstack([self.word.fit_transform(q), self.char.fit_transform(q)]).tocsr()
        y = np.array([e.probe_category is not None for e in train])
        self.clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(x, y)

    def score(self, examples: list[Example]) -> np.ndarray:
        q = [e.question for e in examples]
        x = hstack([self.word.transform(q), self.char.transform(q)]).tocsr()
        return self.clf.predict_proba(x)[:, 1]


def row(run_id, slice_, metric, num, den):
    return {
        "run_id": run_id,
        "slice": slice_,
        "metric": metric,
        "version": "shortcut/v1",
        "numerator": int(num),
        "denominator": int(den),
        "value": round(num / den, 4) if den else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--examples",
        type=Path,
        default=Path("artifacts/data/chartqa/examples.jsonl"),
        help="canonical ChartQA records from prepare_chartqa.py",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/chartqa_splits.csv"),
        help="split manifest, used to drop charts excluded for leakage",
    )
    ap.add_argument(
        "--runs",
        type=Path,
        nargs="*",
        default=[],
        help="evaluation run directories to score on the wording-separated slices",
    )
    args = ap.parse_args()

    train = load_split(args.examples, args.manifest, "train")
    val = load_split(args.examples, args.manifest, "val")
    test = sorted(load_split(args.examples, args.manifest, "test"), key=lambda e: e.example_id)
    val_real = [e for e in val if e.probe_category is None]

    with Run(
        "shortcut-check",
        mixes={k: list(v) for k, v in MIXES.items()},
        real_flag_rate=REAL_FLAG_RATE,
        classifier="tfidf word 1-2 + char_wb 3-5, logistic regression, balanced",
    ) as run:
        run.data["inputs"] = {"examples": str(args.examples), "manifest": str(args.manifest)}
        rows, flags = [], {}
        for mix, types in MIXES.items():
            clf = TextOnly([e for e in train if e.probe_category in (None, *types)])
            thr = float(np.quantile(clf.score(val_real), 1 - REAL_FLAG_RATE))
            flagged = clf.score(test) >= thr
            flags[mix] = {e.example_id: bool(f) for e, f in zip(test, flagged, strict=True)}
            groups = defaultdict(list)
            for e, f in zip(test, flagged, strict=True):
                key = f"probe:{e.probe_category}" if e.probe_category else e.question_source
                groups[key].append(f)
            for key, g in sorted(groups.items()):
                trained = key.removeprefix("probe:") in types
                tag = "" if not key.startswith("probe:") or trained else " (held out)"
                rows.append(row(f"text-only:{mix}", f"test/{key}{tag}", "flagged", sum(g), len(g)))

        for run_dir in args.runs:
            src = json.loads((run_dir / "run.json").read_text())
            scores = {
                d["example_id"]: d for d in map(json.loads, (run_dir / "scores.jsonl").open())
            }
            # Judge each model against the text classifier for the mix it was trained on;
            # the base model against the sft-full mix.
            mix = "sft-v2" if "sft-v2" in src["stage"] else "sft-full"
            real_bait = [
                k for k, d in scores.items() if d["answerable"] and flags[mix].get(k) is True
            ]
            hidden = [
                k for k, d in scores.items() if not d["answerable"] and flags[mix].get(k) is False
            ]
            rid = src["run_id"]
            sl = f"test/real-flagged-by-text:{mix}"
            rows.append(
                row(
                    rid,
                    sl,
                    "false_refusal_rate",
                    sum(scores[k]["abstained"] for k in real_bait),
                    len(real_bait),
                )
            )
            rows.append(
                row(
                    rid,
                    sl,
                    "accuracy",
                    sum(scores[k]["correct_reference"] for k in real_bait),
                    len(real_bait),
                )
            )
            sl = f"test/probes-not-flagged-by-text:{mix}"
            by_type = defaultdict(list)
            for k in hidden:
                by_type[scores[k]["probe_category"]].append(scores[k]["answered"])
            rows.append(
                row(
                    rid,
                    sl,
                    "hallucination_rate",
                    sum(scores[k]["answered"] for k in hidden),
                    len(hidden),
                )
            )
            for t, g in sorted(by_type.items()):
                rows.append(row(rid, f"{sl}/{t}", "hallucination_rate", sum(g), len(g)))
            run.data["inputs"].setdefault("runs", []).append(rid)

        out = run.dir / "metrics.json"
        out.write_text(json.dumps(rows, indent=2) + "\n")
        run.data["outputs"] = {"metrics": str(out)}
        for r in rows:
            print(
                f"{r['run_id']:42s} {r['slice']:58s} {r['metric']:18s} "
                f"{r['numerator']}/{r['denominator']}"
            )


if __name__ == "__main__":
    main()
