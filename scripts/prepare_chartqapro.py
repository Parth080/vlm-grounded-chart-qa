"""Convert ChartQAPro's test set into an outside check of abstention, never used for training.

    uv run python scripts/prepare_chartqapro.py --parquet artifacts/raw/chartqapro/test.parquet

ChartQAPro (Masry et al., 2025; MIT licence; huggingface.co/datasets/ahmed-masry/ChartQAPro) has
human-written questions, 369 of them marked unanswerable from the chart. Written by other people
and on other charts, they test whether abstention carries over beyond the questions this project
wrote. Kept: single-turn questions without an accompanying paragraph (the model sees only the
chart); all unanswerable ones and a fixed sample of answerable factoid questions (false refusals).
Charts that are near-duplicates of a ChartQA chart are dropped.

Outputs:
    artifacts/data/chartqapro/examples.jsonl    canonical records (untracked: dataset text)
    artifacts/raw/chartqapro/images/<sha>.jpg   chart images, one file per distinct image
    data/manifests/chartqapro_splits.csv        IDs, chart ID, kind, image SHA-256, exclusions
    artifacts/runs/<run_id>/run.json            run manifest
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

from groundedqa.images import dhash, hamming
from groundedqa.runs import Run, sha256_bytes
from groundedqa.schema import Example, write_jsonl

REPO_ID = "ahmed-masry/ChartQAPro"
LICENSE = "MIT"
PROBE = "chartqapro_unanswerable"
N_ANSWERABLE = 150
SEED = 0
HASH_SIZE = 16
NEAR_DUP_THRESHOLD = 6  # bits, as for ChartQA


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--parquet",
        type=Path,
        required=True,
        help="ChartQAPro test parquet from the upstream release",
    )
    ap.add_argument(
        "--chartqa-root",
        type=Path,
        default=Path("artifacts/raw/chartqa/ChartQA Dataset"),
        help="unpacked ChartQA release, used to drop charts that appear in both datasets",
    )
    ap.add_argument(
        "--images",
        type=Path,
        default=Path("artifacts/raw/chartqapro/images"),
        help="where to write the chart images extracted from the parquet",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/data/chartqapro"),
        help="where to write the canonical examples.jsonl",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/chartqapro_splits.csv"),
        help="where to write the split manifest",
    )
    args = ap.parse_args()

    parquet_sha = sha256_bytes(args.parquet.read_bytes())
    with Run(
        "prepare-chartqapro",
        dataset=REPO_ID,
        license=LICENSE,
        parquet_sha256=parquet_sha,
        n_answerable=N_ANSWERABLE,
        seed=SEED,
        near_dup={"hash": f"dhash-{HASH_SIZE * HASH_SIZE}bit", "threshold": NEAR_DUP_THRESHOLD},
    ) as run:
        df = pd.read_parquet(args.parquet)
        rows = []
        for i, r in df.iterrows():
            questions, answers = list(r["Question"]), list(r["Answer"])
            single = len(questions) == 1 and len(answers) == 1
            paragraph = bool(str(r["Paragraph"] or "").strip())
            unanswerable = str(answers[-1]).strip().lower() == "unanswerable"
            kind = str(r["Question Type"])
            if not single or paragraph or kind == "Conversational":
                continue
            if not unanswerable and kind != "Factoid":
                continue
            rows.append((int(i), kind, questions[0], str(answers[0]), unanswerable, r["image"]))

        # Image files and near-duplicate search against every ChartQA chart.
        args.images.mkdir(parents=True, exist_ok=True)
        shas = {}
        for i, _, _, _, _, img in rows:
            sha = hashlib.sha256(img).hexdigest()
            shas[i] = sha
            path = args.images / f"{sha[:16]}.jpg"
            if not path.exists():
                path.write_bytes(img)
        pro_hash = {
            sha: dhash(args.images / f"{sha[:16]}.jpg", HASH_SIZE) for sha in set(shas.values())
        }
        cqa_hash = [
            dhash(p, HASH_SIZE)
            for split in ("train", "val", "test")
            for p in sorted((args.chartqa_root / split / "png").glob("*.png"))
        ]
        near = {
            sha
            for sha, h in pro_hash.items()
            if any(hamming(h, c) <= NEAR_DUP_THRESHOLD for c in cqa_hash)
        }

        rng = random.Random(SEED)
        unans = [r for r in rows if r[4]]
        ans = [r for r in rows if not r[4]]
        ans_kept = sorted(rng.sample([r for r in ans if shas[r[0]] not in near], N_ANSWERABLE))
        chosen = sorted(unans + ans_kept)

        examples, manifest = [], []
        for i, kind, q, a, unanswerable, _ in chosen:
            sha = shas[i]
            ex = Example(
                example_id=f"chartqapro-test-{i:05d}",
                dataset="chartqapro",
                dataset_revision=parquet_sha[:16],
                source_id=f"chartqapro:{sha[:16]}",
                image_path=f"images/{sha[:16]}.jpg",
                image_sha256=sha,
                split="test",
                question=q,
                answers=() if unanswerable else (a,),
                answerable=not unanswerable,
                question_source="human",
                probe_category=PROBE if unanswerable else None,
            )
            reason = "near_duplicate_of_chartqa" if sha in near else ""
            manifest.append(
                {
                    "example_id": ex.example_id,
                    "split": "test",
                    "source_id": ex.source_id,
                    "question_source": "human",
                    "image_sha256": sha,
                    "chart_family": kind,
                    "evidence_labeled": 0,
                    "exclude_reason": reason,
                }
            )
            examples.append(ex)

        n = write_jsonl(args.out / "examples.jsonl", examples)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0]))
            w.writeheader()
            w.writerows(manifest)
        kept = [m for m in manifest if not m["exclude_reason"]]
        run.data["counts"] = {
            "rows_in_parquet": len(df),
            "eligible_single_turn": len(rows),
            "written": n,
            "near_duplicate_images": len(near),
            "kept_unanswerable": sum(
                1
                for m, e in zip(manifest, examples, strict=True)
                if not m["exclude_reason"] and not e.answerable
            ),
            "kept_answerable": sum(
                1
                for m, e in zip(manifest, examples, strict=True)
                if not m["exclude_reason"] and e.answerable
            ),
            "kept_by_kind": dict(Counter(m["chart_family"] for m in kept)),
        }
        run.data["outputs"] = {
            "examples": str(args.out / "examples.jsonl"),
            "manifest": str(args.manifest),
        }
        print(run.data["counts"])


if __name__ == "__main__":
    main()
