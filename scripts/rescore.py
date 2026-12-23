"""Re-score a finished evaluation run with the current parser and metrics, without a model.

    uv run python scripts/rescore.py --run artifacts/runs/<run_id> [--examples PATH]

Reads the run's raw model text (predictions.jsonl), parses it again with the current output
format, scores it against the examples, and writes a new run `<stage>-rescored` that records the
source run and both parser versions. Generation outputs are unchanged, so checkpoints scored
with different parser versions can be compared on equal terms.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from groundedqa.metrics import METRICS_VERSION, score_example, summarize_by_slice
from groundedqa.parse import OUTPUT_FORMAT, parse_output
from groundedqa.runs import Run
from groundedqa.schema import Prediction, read_examples, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--run",
        required=True,
        type=Path,
        help="run directory to rescore in place, from artifacts/runs/",
    )
    ap.add_argument(
        "--examples",
        type=Path,
        default=Path("artifacts/data/chartqa/examples.jsonl"),
        help="canonical records holding the reference answers",
    )
    args = ap.parse_args()

    src = json.loads((args.run / "run.json").read_text())
    old = [
        Prediction.from_dict(json.loads(line)) for line in (args.run / "predictions.jsonl").open()
    ]
    by_id = {e.example_id: e for e in read_examples(args.examples)}
    examples = [by_id[p.example_id] for p in old]

    with Run(
        f"{src['stage']}-rescored",
        source_run=src["run_id"],
        source_output_format=src.get("settings", {}).get("output_format"),
        output_format=OUTPUT_FORMAT,
        metrics_version=METRICS_VERSION,
    ) as run:
        preds = []
        for p in old:
            q = parse_output(p.raw_text)
            preds.append(
                Prediction(
                    example_id=p.example_id,
                    run_id=run.run_id,
                    raw_text=p.raw_text,
                    parse_ok=q.parse_ok,
                    parse_mode=q.mode,
                    answer=q.answer,
                    abstain=q.abstain,
                    evidence=q.evidence,
                    error=q.error,
                    match=q.match,
                )
            )
        scores = [score_example(e, p) for e, p in zip(examples, preds, strict=True)]
        metrics = [{"run_id": run.run_id, **r} for r in summarize_by_slice(scores)]
        write_jsonl(run.dir / "predictions.jsonl", preds)
        (run.dir / "scores.jsonl").write_text(
            "".join(json.dumps(s.to_dict()) + "\n" for s in scores)
        )
        (run.dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        with (run.dir / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)
        if (args.run / "checks.json").is_file():
            shutil.copy(args.run / "checks.json", run.dir / "checks.json")
        changed = sum(
            (a.parse_ok, a.answer, a.abstain) != (b.parse_ok, b.answer, b.abstain)
            for a, b in zip(old, preds, strict=True)
        )
        run.data["counts"] = {
            "examples": len(preds),
            "parse_ok": sum(p.parse_ok for p in preds),
            "parse_changed_vs_source": changed,
        }

    for r in metrics:
        if r["slice"].endswith("/all"):
            print(f"{r['metric']:26s} {r['version']:20s} {r['numerator']}/{r['denominator']}")
    print(f"changed parses: {changed} | run: {run.dir}")


if __name__ == "__main__":
    main()
