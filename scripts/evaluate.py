"""Evaluate a model (base or with adapter) on a ChartQA split and its probes.

    uv run python scripts/evaluate.py --config configs/smoke_local.yaml

Writes to artifacts/runs/<run_id>/:
    generations.jsonl  raw text, timing and token counts per example
    predictions.jsonl  parsed predictions (groundedqa.schema.Prediction)
    scores.jsonl       per-example scores
    metrics.json/.csv  per-slice metrics with numerators and denominators
    checks.json        image-sensitivity check (if enabled)
    run.json           run manifest
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from PIL import Image

from groundedqa.config import load_config
from groundedqa.inference import generate, load_model, load_split, select
from groundedqa.metrics import METRICS_VERSION, score_example, summarize_by_slice
from groundedqa.parse import OUTPUT_FORMAT, parse_output
from groundedqa.prompting import image_kwargs
from groundedqa.runs import Run, device_info, peak_memory, sha256_bytes
from groundedqa.schema import Prediction, write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--shard", default="0/1", help="K/N: evaluate every N-th example from K")
    ap.add_argument("--run-dir-file", type=Path, help="write the run directory path here")
    args = ap.parse_args()
    shard, num_shards = (int(x) for x in args.shard.split("/"))
    cfg_bytes, cfg = load_config(args.config)
    m, d, g, img = cfg["model"], cfg["data"], cfg["generation"], cfg.get("image", {})
    prompt = cfg.get("prompt", "prompt/v1")  # configs written before prompt/v2 used v1

    stage = cfg["stage"] if num_shards == 1 else f"{cfg['stage']}-shard{shard}of{num_shards}"
    with Run(
        stage,
        shard=args.shard,
        config=cfg,
        config_path=str(args.config),
        config_sha256=sha256_bytes(cfg_bytes),
        prompt_version=prompt,
        output_format=OUTPUT_FORMAT,
        metrics_version=METRICS_VERSION,
    ) as run:
        examples = select(load_split(d["examples"], d["manifest"], d["split"]), d.get("per_slice"))
        if d.get("probe_categories"):  # evaluate only these probe types
            examples = [e for e in examples if e.probe_category in d["probe_categories"]]
        examples = examples[shard::num_shards]
        root = Path(d["images_root"])
        run.data["device"] = device_info(m["device"])
        model, processor = load_model(
            m["id"], m["revision"], m["dtype"], m["device"], m.get("cache_dir"), m.get("adapter")
        )
        img_kw = image_kwargs(img.get("min_tokens"), img.get("max_tokens"))

        gens, preds = [], []
        bs = g["batch_size"]
        wall_start = time.perf_counter()
        for i in range(0, len(examples), bs):
            chunk = examples[i : i + bs]
            batch = [(e, Image.open(root / e.image_path).convert("RGB")) for e in chunk]
            out = generate(model, processor, batch, g["max_new_tokens"], img_kw, prompt)
            for e, gen in zip(chunk, out, strict=True):
                p = parse_output(gen.text)
                gens.append(gen.__dict__)
                preds.append(
                    Prediction(
                        example_id=e.example_id,
                        run_id=run.run_id,
                        raw_text=gen.text,
                        parse_ok=p.parse_ok,
                        parse_mode=p.mode,
                        answer=p.answer,
                        abstain=p.abstain,
                        evidence=p.evidence,
                        error=p.error,
                    )
                )
            print(f"{min(i + bs, len(examples))}/{len(examples)}", flush=True)

        wall_seconds = time.perf_counter() - wall_start
        scores = [score_example(e, p) for e, p in zip(examples, preds, strict=True)]
        metrics = [{"run_id": run.run_id, **r} for r in summarize_by_slice(scores)]

        out_dir = run.dir
        (out_dir / "generations.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gens)
        )
        write_jsonl(out_dir / "predictions.jsonl", preds)
        (out_dir / "scores.jsonl").write_text(
            "".join(json.dumps(s.to_dict()) + "\n" for s in scores)
        )
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        with (out_dir / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)

        checks = cfg.get("checks", {})
        if checks.get("blank_image") and shard == 0:
            n = checks["blank_image"]
            pairs = []
            for e in [x for x in examples if x.answerable][:n]:
                real = Image.open(root / e.image_path).convert("RGB")
                blank = Image.new("RGB", real.size, "white")
                a = generate(model, processor, [(e, real)], g["max_new_tokens"], img_kw, prompt)[
                    0
                ].text
                b = generate(model, processor, [(e, blank)], g["max_new_tokens"], img_kw, prompt)[
                    0
                ].text
                pairs.append({"example_id": e.example_id, "real": a, "blank": b, "changed": a != b})
            (out_dir / "checks.json").write_text(
                json.dumps(
                    {
                        "blank_image": pairs,
                        "changed": sum(p["changed"] for p in pairs),
                        "total": len(pairs),
                    },
                    indent=2,
                )
                + "\n"
            )
            run.data["counts"]["blank_image_changed"] = (
                f"{sum(p['changed'] for p in pairs)}/{len(pairs)}"
            )

        run.data["counts"].update(
            {
                "examples": len(examples),
                "parse_ok": sum(p.parse_ok for p in preds),
                "hit_max_new_tokens": sum(x["output_tokens"] >= g["max_new_tokens"] for x in gens),
            }
        )
        run.data["memory"] = peak_memory(m["device"])
        seconds = sum(x["batch_seconds"] / x["batch_size"] for x in gens)
        run.data["timing"] = {
            "generate_seconds_total": round(seconds, 2),
            "seconds_per_example": round(seconds / max(1, len(gens)), 3),
            "batch_size": g["batch_size"],
            "wall_seconds": round(wall_seconds, 2),  # generation loop, including image loading
        }
        run.data["outputs"] = {"dir": str(out_dir)}

    for r in metrics:
        if r["slice"].endswith("/all"):
            print(f"{r['metric']:26s} {r['version']:20s} {r['numerator']}/{r['denominator']}")
    print(f"run: {run.dir}")
    if args.run_dir_file:
        args.run_dir_file.write_text(str(run.dir))


if __name__ == "__main__":
    main()
