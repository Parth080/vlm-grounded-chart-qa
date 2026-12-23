"""Measure accuracy, generation latency and VRAM at fixed visual-token caps on one GPU."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from groundedqa.config import load_config
from groundedqa.inference import load_split, select
from groundedqa.runs import Run, sha256_bytes


def summarize(run_dir: Path, split: str) -> dict:
    meta = json.loads((run_dir / "run.json").read_text())
    scores = json.loads((run_dir / "metrics.json").read_text())
    with (run_dir / "generations.jsonl").open() as f:
        generations = [json.loads(line) for line in f]
    batch_size = meta["timing"]["batch_size"]
    batches = generations[::batch_size]
    batch_times = [g["batch_seconds"] for g in batches]
    preproc = [g["batch_preprocess_seconds"] for g in batches]
    service_times = [gen + prep for gen, prep in zip(batch_times, preproc, strict=True)]
    dimensions = [(g["processed_height"], g["processed_width"]) for g in generations]
    wall = meta["timing"]["wall_seconds"]
    quality = {
        row["metric"]: row["value"]
        for row in scores
        if row["slice"] == f"{split}/all" and row["version"] != "relaxed_norm/v1"
    }
    return {
        "status": "completed",
        "run_id": meta["run_id"],
        "examples": len(generations),
        "mean_image_tokens": round(np.mean([g["image_tokens"] for g in generations]), 1),
        "max_processed_height": max(h for h, _ in dimensions),
        "max_processed_width": max(w for _, w in dimensions),
        "p50_batch_preprocess_ms": round(float(np.median(preproc)) * 1000),
        "p50_batch_generation_ms": round(float(np.median(batch_times)) * 1000),
        "p95_batch_service_ms": round(float(np.quantile(service_times, 0.95)) * 1000),
        "wall_seconds": wall,
        "examples_per_second": round(len(generations) / wall, 3),
        "output_tokens_per_second": round(sum(g["output_tokens"] for g in generations) / wall, 2),
        **meta["memory"],
        **quality,
    }


def mark_pareto(results: list[dict]) -> None:
    completed = [r for r in results if r["status"] == "completed" and "peak_allocated_gb" in r]
    fields = (
        "hallucination_rate",
        "false_refusal_rate",
        "p95_batch_service_ms",
        "peak_allocated_gb",
    )
    comparison = [(-r["accuracy"], *(r[k] for k in fields)) for r in completed]
    for row, target in zip(completed, comparison, strict=True):
        row["pareto"] = not any(
            other_row["batch_size"] == row["batch_size"]
            and other != target
            and all(a <= b for a, b in zip(other, target, strict=True))
            for other_row, other in zip(completed, comparison, strict=True)
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="evaluation config; the sweep overrides its visual-token cap and batch size",
    )
    ap.add_argument(
        "--caps",
        type=int,
        nargs="+",
        default=[128, 256, 512],
        help="visual-token caps per image to compare",
    )
    ap.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 4],
        help="batch sizes to compare; every cap runs at every batch size",
    )
    ap.add_argument(
        "--per-slice",
        type=int,
        default=12,
        help="questions drawn from each evaluation slice, identical across settings",
    )
    ap.add_argument("--setting-timeout", type=float, default=450, help="seconds per setting")
    args = ap.parse_args()
    if min(*args.caps, *args.batch_sizes, args.per_slice, args.setting_timeout) <= 0:
        ap.error("caps, batch sizes, examples per slice and timeout must be positive")
    if len(set(args.caps)) < 3:
        ap.error("choose at least three distinct caps")

    raw, base = load_config(args.config)
    data = base["data"]
    if data.get("ids_file") or data.get("probe_categories"):
        ap.error("use the full-split evaluation config for the checkpoint")
    split = data["split"]
    examples = select(load_split(data["examples"], data["manifest"], split), args.per_slice)
    if len({ex.answerable for ex in examples}) != 2:
        ap.error("the selected split must include answerable and unanswerable examples")

    with Run("resolution-sweep", config_sha256=sha256_bytes(raw), split=split) as run:
        ids = run.dir / "examples.txt"
        ids.write_text("\n".join(ex.example_id for ex in examples) + "\n")
        progress_path = run.dir / "progress.json"
        job_id = os.environ.get("GROUNDEDQA_MODAL_JOB_ID")
        if job_id:
            signature = sha256_bytes(raw + ids.read_bytes())[:12]
            progress_path = Path("artifacts/modal-jobs") / f"{job_id}-sweep-{signature}.json"
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        completed = json.loads(progress_path.read_text()) if progress_path.exists() else {}
        results = []
        for cap, batch in product(dict.fromkeys(args.caps), dict.fromkeys(args.batch_sizes)):
            key = f"{cap}-{batch}"
            if key in completed:
                print(f"Reusing completed setting {key}", flush=True)
                results.append(completed[key])
                continue
            name = f"{run.run_id}-cap{cap}-batch{batch}"
            config = deepcopy(base)
            config.update(stage=name, image={"max_tokens": cap}, checks={})
            config["data"].update(per_slice=None, ids_file=str(ids))
            config["generation"]["batch_size"] = batch
            config_path = run.dir / f"cap{cap}-batch{batch}.yaml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
            run_pointer = config_path.with_suffix(".run")
            log_path = config_path.with_suffix(".log")
            cmd = [
                sys.executable,
                "scripts/evaluate.py",
                "--config",
                str(config_path),
                "--run-dir-file",
                str(run_pointer),
            ]
            row = {"max_image_tokens": cap, "batch_size": batch}
            with log_path.open("w") as log:
                try:
                    result = subprocess.run(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=args.setting_timeout,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    row["status"] = "timeout"
                else:
                    if result.returncode == 0:
                        row.update(summarize(Path(run_pointer.read_text().strip()), split))
                    else:
                        tail = log_path.read_text(errors="replace")[-4000:].lower()
                        row["status"] = "out_of_memory" if "out of memory" in tail else "failed"
                        row["exit_code"] = result.returncode
            if row["status"] == "completed":
                log_path.unlink()
            else:
                row["log"] = str(log_path)
            results.append(row)
            completed[key] = row
            pending = progress_path.with_suffix(".tmp")
            pending.write_text(json.dumps(completed, indent=2) + "\n")
            pending.replace(progress_path)
            print(json.dumps(row), flush=True)

        mark_pareto(results)
        (run.dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        fields = list(dict.fromkeys(key for row in results for key in row))
        with (run.dir / "metrics.csv").open("w", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        run.data["counts"] = {"examples_per_setting": len(examples), "settings": len(results)}
        run.data["outputs"] = {"dir": str(run.dir)}
        print(f"run: {run.dir}")


if __name__ == "__main__":
    main()
