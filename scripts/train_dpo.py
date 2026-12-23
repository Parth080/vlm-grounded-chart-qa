"""DPO on preference pairs, continuing the SFT LoRA adapter; resumable like train_sft.py.

    uv run python scripts/train_dpo.py --config configs/dpo_v1.yaml

The reference model is the starting SFT adapter. Its log-probabilities for every chosen and
rejected reply are computed once before training (no second model in memory) and cached next to
the output directory, keyed by the model, adapter, prompt, image settings and pairs, so a trial
run and the full run share them. Checkpoints get a COMPLETE.json marker;
on restart the newest valid one is resumed.

Writes to artifacts/runs/<run_id>/: run.json, batch_check.json, train_log.jsonl, adapter/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from groundedqa.config import load_config
from groundedqa.dpo import Pair, PairCollator, dpo_loss, sequence_logps
from groundedqa.prompting import IGNORE_INDEX, image_kwargs
from groundedqa.runs import Run, device_info, peak_memory, sha256_bytes
from groundedqa.schema import read_examples
from groundedqa.training import (
    ExampleDataset,
    checkpoint_marker,
    load_adapter_for_training,
    read_marker,
)


def latest_local(output_dir: Path) -> Path | None:
    marked = [p for p in output_dir.glob("checkpoint-*") if read_marker(p)]
    return max(marked, key=lambda p: int(p.name.split("-")[1]), default=None)


def reference_logps(model, collator, pairs, cache: Path, key: dict) -> dict[str, list[float]]:
    """Log-probabilities of (chosen, rejected) under the starting adapter, cached on disk."""
    import torch

    if cache.is_file():
        saved = json.loads(cache.read_text())
        if saved["key"] == key:
            print(f"reference log-probs: reusing {cache}", flush=True)
            return saved["logps"]
    model.eval()
    out: dict[str, list[float]] = {}
    start = time.perf_counter()
    with torch.no_grad():
        for i, pair in enumerate(pairs):
            batch = collator([pair])
            batch.pop("pair_ids")
            batch = {k: v.to(model.device) for k, v in batch.items()}
            logps, _ = sequence_logps(model, batch)
            out[pair.example_id] = [float(x) for x in logps]
            if (i + 1) % 100 == 0:
                print(f"reference {i + 1}/{len(pairs)}", flush=True)
    model.train()
    cache.write_text(json.dumps({"key": key, "logps": out}) + "\n")
    print(f"reference log-probs: {len(out)} pairs in {time.perf_counter() - start:.0f} s")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="DPO config (see configs/dpo_v1.yaml); names the base, adapter and pair file",
    )
    ap.add_argument("--max-pairs", type=int, help="use only the first N pairs (smoke tests)")
    args = ap.parse_args()
    cfg_bytes, cfg = load_config(args.config)
    m, d, t, img = cfg["model"], cfg["data"], cfg["train"], cfg.get("image", {})
    config_sha = sha256_bytes(cfg_bytes)
    if m["device"].startswith("cuda"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    set_seed(t["seed"])
    pairs_path = Path(cfg["pairs"]["file"])
    pairs = [Pair(**json.loads(line)) for line in pairs_path.open(encoding="utf-8")]
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    data_sha = sha256_bytes("\n".join(json.dumps(p.to_dict()) for p in pairs).encode())

    settings = {"config": cfg, "config_sha256": config_sha, "prompt_version": cfg["prompt"]}
    with Run(cfg["stage"], **settings) as run:
        run.data["device"] = device_info(m["device"])
        wanted = {p.example_id for p in pairs}
        by_id = {e.example_id: e for e in read_examples(d["examples"]) if e.example_id in wanted}
        if len(by_id) != len(wanted):
            raise SystemExit(f"{len(wanted) - len(by_id)} pair examples missing from the data")
        kinds: dict[str, int] = {}
        for p in pairs:
            kinds[p.kind] = kinds.get(p.kind, 0) + 1
        run.data["data"] = {"pairs": len(pairs), "by_kind": kinds, "data_sha256": data_sha}

        model, processor, info = load_adapter_for_training(
            m, m["adapter"], t["quantize_4bit"], m["device"]
        )
        run.data["model"] = info
        print(json.dumps(info, indent=2))
        collator = PairCollator(
            processor,
            Path(d["images_root"]),
            by_id,
            t["max_length"],
            image_kwargs(img.get("min_tokens"), img.get("max_tokens")),
            cfg["prompt"],
        )

        batch = collator(pairs[:1])
        texts = [
            processor.tokenizer.decode([x for x in row.tolist() if x != IGNORE_INDEX])
            for row in batch["labels"]
        ]
        (run.dir / "batch_check.json").write_text(
            json.dumps(
                {
                    "shapes": {k: list(v.shape) for k, v in batch.items() if hasattr(v, "shape")},
                    "pair": pairs[0].to_dict(),
                    "supervised_text_chosen": texts[0],
                    "supervised_text_rejected": texts[1],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )

        output_dir = Path(t["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        # The reference log-probs depend only on the starting model, the pairs and how they are
        # encoded, not on training settings: a short trial run's cache serves the full run.
        key = {
            "model": m,
            "prompt": cfg["prompt"],
            "image": img,
            "max_length": t["max_length"],
            "data_sha256": data_sha,
        }
        key_sha = sha256_bytes(json.dumps(key, sort_keys=True).encode())[:16]
        cache = output_dir.parent / "dpo-reference-cache" / f"{key_sha}.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        ref = reference_logps(model, collator, pairs, cache, key)
        run.data["reference_cache"] = str(cache)

        resume = latest_local(output_dir)
        if resume is not None:
            marker = read_marker(resume)
            if (marker["config_sha256"], marker["data_sha256"]) != (config_sha, data_sha):
                raise SystemExit(f"{resume} was made with a different config or data; not resuming")
            print(f"resuming from {resume} (step {marker['global_step']})")
        run.data["resumed_from"] = str(resume) if resume else None

        beta, nll_weight = t["beta"], t.get("nll_weight", 0.0)
        # Resuming from the final checkpoint makes the Trainer run one extra step (seen in the
        # local smoke test). With a schedule that ends at zero that step cannot change the weights.
        if t["scheduler"] not in ("cosine", "linear"):
            raise SystemExit("use a learning-rate schedule that decays to zero (cosine or linear)")
        log_path = run.dir / "train_log.jsonl"

        class DPOTrainer(Trainer):
            stats: dict[str, list[float]] = {}

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                ids = inputs.pop("pair_ids")
                reference = torch.tensor(
                    [v for i in ids for v in ref[i]], device=inputs["input_ids"].device
                )
                logps, n_tokens = sequence_logps(model, inputs)
                loss, margin = dpo_loss(logps, reference, beta, n_tokens, nll_weight)
                s = self.stats
                s.setdefault("reward_margin", []).append(float(margin.mean()))
                s.setdefault("reward_accuracy", []).append(float((margin > 0).float().mean()))
                s.setdefault("logp_chosen", []).append(float(logps[0::2].detach().mean()))
                s.setdefault("logp_rejected", []).append(float(logps[1::2].detach().mean()))
                return loss

            def log(self, logs, *a, **kw):
                for k, v in self.stats.items():
                    logs[k] = round(sum(v) / len(v), 4)
                self.stats.clear()
                super().log(logs, *a, **kw)

        class Hooks(TrainerCallback):
            def on_log(self, args_, state, control, logs=None, **kw):
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

            def on_save(self, args_, state, control, **kw):
                ckpt = Path(args_.output_dir) / f"checkpoint-{state.global_step}"
                marker = checkpoint_marker(state.global_step, config_sha, data_sha)
                (ckpt / "COMPLETE.json").write_text(json.dumps(marker, indent=2) + "\n")

        targs = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=t["per_device_pairs"],
            gradient_accumulation_steps=t["grad_accum"],
            learning_rate=t["learning_rate"],
            lr_scheduler_type=t["scheduler"],
            warmup_steps=t["warmup_ratio"],  # a float below 1 is a ratio of total steps
            num_train_epochs=t.get("epochs", 1),
            max_steps=t.get("max_steps", -1),
            logging_steps=t["logging_steps"],
            save_steps=t["save_steps"],
            save_total_limit=2,
            fp16=t["fp16"],
            gradient_checkpointing=False,  # enabled when the model is loaded
            remove_unused_columns=False,
            report_to=[],
            seed=t["seed"],
            optim=t.get("optim", "adamw_torch"),
            max_grad_norm=1.0,
        )
        trainer = DPOTrainer(
            model=model,
            args=targs,
            train_dataset=ExampleDataset(pairs),
            data_collator=collator,
            callbacks=[Hooks()],
        )
        # The DPO loss is a mean over the pairs of one micro-batch; the Trainer must still divide
        # it by the accumulation steps (it skips that when it thinks the model already did).
        trainer.loss_is_scaled_for_ga = False
        start = time.perf_counter()
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        run.data["train"] = {
            "global_step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "train_loss": result.training_loss,
            "seconds": round(time.perf_counter() - start, 1),
        }
        run.data["memory"] = peak_memory(m["device"])

        adapter_dir = run.dir / "adapter"
        model.save_pretrained(adapter_dir)
        (adapter_dir / "README.md").unlink(missing_ok=True)  # PEFT's placeholder card
        (adapter_dir / "TRAINING.json").write_text(
            json.dumps(
                {
                    "run_id": run.run_id,
                    "method": "dpo",
                    "initial_adapter": str(m["adapter"]),
                    "config_sha256": config_sha,
                    "data_sha256": data_sha,
                    "global_step": trainer.state.global_step,
                    "base_model": m["id"],
                    "base_revision": m["revision"],
                },
                indent=2,
            )
            + "\n"
        )
        final = output_dir / "final_adapter"
        shutil.rmtree(final, ignore_errors=True)
        shutil.copytree(adapter_dir, final)
        run.data["outputs"] = {"adapter": str(adapter_dir), "final_adapter": str(final)}
    print(json.dumps(run.data.get("train", {}), indent=2))
    print(f"run: {run.dir}")


if __name__ == "__main__":
    main()
