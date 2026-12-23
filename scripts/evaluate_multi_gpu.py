"""Run scripts/evaluate.py on several GPUs at once and merge the shards into one run.

    python scripts/evaluate_multi_gpu.py --config configs/baseline_test.yaml [--gpus 2]

Shard K evaluates every N-th example from K on GPU K. The merged run re-scores the combined
predictions in the original example order, recomputes metrics, records each shard's device,
memory and timing, and stores each shard's run.json under shards/. Shard run directories are
removed after a successful merge.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from groundedqa.config import load_config
from groundedqa.inference import load_split, select
from groundedqa.metrics import METRICS_VERSION, score_example, summarize_by_slice
from groundedqa.parse import OUTPUT_FORMAT
from groundedqa.runs import Run, sha256_bytes
from groundedqa.schema import Prediction, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="evaluation config, sharded across the available GPUs",
    )
    ap.add_argument("--gpus", type=int, default=None, help="default: all visible CUDA devices")
    args = ap.parse_args()
    if args.gpus is None:
        import torch

        args.gpus = torch.cuda.device_count()
    n = args.gpus
    if n < 1:
        raise SystemExit("no CUDA devices")

    cfg_bytes, cfg = load_config(args.config)
    d = cfg["data"]
    tmp = Path("artifacts/tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    procs = []
    for k in range(n):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}
        cmd = [
            sys.executable,
            "scripts/evaluate.py",
            "--config",
            str(args.config),
            "--shard",
            f"{k}/{n}",
            "--run-dir-file",
            str(tmp / f"shard{k}.txt"),
        ]
        print("+", " ".join(cmd), f"(GPU {k})", flush=True)
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"shard exit codes: {codes}")

    shard_dirs = [Path((tmp / f"shard{k}.txt").read_text().strip()) for k in range(n)]
    examples = select(load_split(d["examples"], d["manifest"], d["split"]), d.get("per_slice"))
    if d.get("probe_categories"):  # same filter as scripts/evaluate.py
        examples = [e for e in examples if e.probe_category in d["probe_categories"]]

    with Run(
        cfg["stage"],
        config=cfg,
        config_path=str(args.config),
        config_sha256=sha256_bytes(cfg_bytes),
        prompt_version=cfg.get("prompt", "prompt/v1"),
        output_format=OUTPUT_FORMAT,
        metrics_version=METRICS_VERSION,
        num_shards=n,
    ) as run:
        preds, gens, checks = {}, {}, None
        shard_meta = []
        for k, sd in enumerate(shard_dirs):
            for line in (sd / "predictions.jsonl").open():
                p = Prediction.from_dict(json.loads(line))
                p.run_id = run.run_id
                preds[p.example_id] = p
            for line in (sd / "generations.jsonl").open():
                g = json.loads(line)
                gens[g["example_id"]] = g
            if (sd / "checks.json").is_file():
                checks = json.loads((sd / "checks.json").read_text())
            meta = json.loads((sd / "run.json").read_text())
            shard_meta.append(meta)
            (run.dir / "shards").mkdir(exist_ok=True)
            shutil.copy(sd / "run.json", run.dir / "shards" / f"shard{k}_run.json")

        missing = [e.example_id for e in examples if e.example_id not in preds]
        if missing:
            raise SystemExit(f"{len(missing)} examples have no prediction, e.g. {missing[:3]}")
        ordered = [preds[e.example_id] for e in examples]
        scores = [score_example(e, p) for e, p in zip(examples, ordered, strict=True)]
        metrics = [{"run_id": run.run_id, **r} for r in summarize_by_slice(scores)]

        write_jsonl(run.dir / "predictions.jsonl", ordered)
        (run.dir / "generations.jsonl").write_text(
            "".join(json.dumps(gens[e.example_id], ensure_ascii=False) + "\n" for e in examples)
        )
        (run.dir / "scores.jsonl").write_text(
            "".join(json.dumps(s.to_dict()) + "\n" for s in scores)
        )
        (run.dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        with (run.dir / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)
        if checks:
            (run.dir / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
            run.data["counts"]["blank_image_changed"] = f"{checks['changed']}/{checks['total']}"

        max_new = cfg["generation"]["max_new_tokens"]
        run.data["counts"].update(
            {
                "examples": len(examples),
                "parse_ok": sum(p.parse_ok for p in ordered),
                "hit_max_new_tokens": sum(g["output_tokens"] >= max_new for g in gens.values()),
            }
        )
        run.data["device"] = [m.get("device") for m in shard_meta]
        run.data["memory"] = [m.get("memory") for m in shard_meta]
        run.data["timing"] = {
            "wall_seconds": max(m["timing"]["wall_seconds"] for m in shard_meta),
            "generate_seconds_total": round(
                sum(m["timing"]["generate_seconds_total"] for m in shard_meta), 2
            ),
            "per_shard": [m["timing"] for m in shard_meta],
        }
        run.data["shards"] = [m["run_id"] for m in shard_meta]
        run.data["outputs"] = {"dir": str(run.dir)}

    for sd in shard_dirs:
        shutil.rmtree(sd)
    for r in metrics:
        if r["slice"].endswith("/all"):
            print(f"{r['metric']:26s} {r['version']:20s} {r['numerator']}/{r['denominator']}")
    print(f"run: {run.dir}")


if __name__ == "__main__":
    main()
