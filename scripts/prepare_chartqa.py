"""Convert ChartQA to canonical records, write the split manifest and run the leakage audit.

    uv run python scripts/prepare_chartqa.py --root "artifacts/raw/chartqa/ChartQA Dataset"

Outputs:
    artifacts/data/chartqa/examples.jsonl  canonical records (untracked: contains dataset text)
    data/manifests/chartqa_splits.csv      IDs, split, chart ID, question source, image SHA-256
    data/manifests/chartqa_audit.json      counts, manifest digest and leakage findings
    artifacts/runs/<run_id>/run.json       run manifest
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

from groundedqa.data import chartqa
from groundedqa.data.leakage import audit, exclusions
from groundedqa.images import dhash
from groundedqa.runs import Run, sha256_bytes
from groundedqa.schema import write_jsonl

HASH_SIZE = 16  # 256-bit dHash
NEAR_DUP_THRESHOLD = 6  # bits
TITLE_MIN_AGREEMENT = 0.5  # share of table cells that must match for same-title charts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="unpacked 'ChartQA Dataset' folder")
    ap.add_argument("--out", type=Path, default=Path("artifacts/data/chartqa"))
    ap.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    args = ap.parse_args()

    with Run(
        "prepare-chartqa",
        dataset=chartqa.REPO_ID,
        revision=chartqa.REVISION,
        license=chartqa.LICENSE,
        near_dup={"hash": f"dhash-{HASH_SIZE * HASH_SIZE}bit", "threshold": NEAR_DUP_THRESHOLD},
        title_rule={"min_value_agreement": TITLE_MIN_AGREEMENT, "min_title_words": 4},
    ) as run:
        examples = list(chartqa.iter_examples(args.root))
        n = write_jsonl(args.out / "examples.jsonl", examples)

        imgname = {e.source_id: e.image_path.rsplit("/", 1)[1] for e in examples}
        split_of = {e.source_id: e.split for e in examples}
        hashes = {
            sid: dhash(args.root / split_of[sid] / "png" / name, HASH_SIZE)
            for sid, name in imgname.items()
        }
        tables = {
            sid: chartqa.table_digest(chartqa.table_path(args.root, split_of[sid], name))
            for sid, name in imgname.items()
        }
        report = audit(
            examples,
            hashes,
            NEAR_DUP_THRESHOLD,
            HASH_SIZE * HASH_SIZE,
            content={"same_data_table": {sid: d for sid, d in tables.items() if d is not None}},
        )
        charts = {sid: (split_of[sid], name) for sid, name in imgname.items()}
        report.add_groups(
            "same_title_and_values",
            chartqa.same_title_groups(args.root, charts, TITLE_MIN_AGREEMENT),
        )
        excluded = exclusions(report)

        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(
            [
                "example_id",
                "split",
                "source_id",
                "question_source",
                "image_sha256",
                "exclude_reason",
            ]
        )
        for e in examples:
            reason = excluded.get(f"{e.split}:{e.source_id}", "")
            w.writerow(
                [e.example_id, e.split, e.source_id, e.question_source, e.image_sha256, reason]
            )
        manifest = buf.getvalue().encode()
        args.manifests.mkdir(parents=True, exist_ok=True)
        manifest_path = args.manifests / "chartqa_splits.csv"
        manifest_path.write_bytes(manifest)

        def slice_counts(rows):
            return dict(sorted(Counter(f"{e.split}/{e.question_source}" for e in rows).items()))

        kept = [e for e in examples if f"{e.split}:{e.source_id}" not in excluded]
        summary = {
            "dataset": chartqa.REPO_ID,
            "revision": chartqa.REVISION,
            "license": chartqa.LICENSE,
            "manifest": manifest_path.name,
            "manifest_sha256": sha256_bytes(manifest),
            "run_id": run.run_id,
            "policy": "Hard leaks across splits (same image bytes; same normalized data table; "
            "same title and row labels with at least half the table values equal) keep the copy "
            "in the highest-priority split (test > val > train); other copies are excluded. "
            "Near-duplicates by image hash are listed for review only.",
            "examples_by_slice": slice_counts(examples),
            "kept_examples_by_slice": slice_counts(kept),
            "tables_without_data_rows": sum(d is None for d in tables.values()),
            "excluded_charts": excluded,
            "leakage": report.to_dict(),
        }
        audit_path = args.manifests / "chartqa_audit.json"
        audit_path.write_text(json.dumps(summary, indent=2) + "\n")

        run.data["inputs"] = {"root": str(args.root)}
        run.data["outputs"] = {
            "examples": str(args.out / "examples.jsonl"),
            "manifest": str(manifest_path),
            "audit": str(audit_path),
        }
        run.data["counts"] = {
            "examples": n,
            "images": len(imgname),
            "shared_source_ids": len(report.shared_source_ids),
            "shared_image_bytes_groups": len(report.shared_digests),
            "content_groups": dict(Counter(g["check"] for g in report.shared_content)),
            "near_duplicate_pairs_for_review": len(report.near_duplicates),
            "excluded_charts": len(excluded),
            "excluded_examples": n - len(kept),
        }
        run.data["manifest_sha256"] = summary["manifest_sha256"]

    print(json.dumps(run.data["counts"], indent=2))
    print(f"run: {run.dir / 'run.json'}")


if __name__ == "__main__":
    main()
