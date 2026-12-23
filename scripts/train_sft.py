"""Supervised fine-tuning with LoRA/QLoRA, resumable across sessions.

    uv run python scripts/train_sft.py --config configs/sft_smoke_local.yaml

Each saved checkpoint gets a COMPLETE.json marker (global step, config and data digests) and,
when `hub.repo` is set, is uploaded to `<hub.path>/last` in one atomic commit. On start, the
newest marked checkpoint (local first, then the Hub) is validated against the current config and
data digests and training resumes from it; a mismatch stops the run. `--stop-after-step` ends the
process right after a save, to test recovery.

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
from groundedqa.data.charts import load_summaries
from groundedqa.data.checks import load_checks
from groundedqa.inference import load_split
from groundedqa.prompting import IGNORE_INDEX, image_kwargs
from groundedqa.runs import Run, device_info, peak_memory, sha256_bytes
from groundedqa.training import (
    Collator,
    ExampleDataset,
    build_model,
    checkpoint_marker,
    ids_digest,
    load_adapter_for_training,
    read_marker,
    select_sft,
)


def latest_local(output_dir: Path) -> Path | None:
    marked = [p for p in output_dir.glob("checkpoint-*") if read_marker(p)]
    return max(marked, key=lambda p: int(p.name.split("-")[1]), default=None)


def fetch_hub(repo: str, path: str, output_dir: Path) -> Path | None:
    from huggingface_hub import snapshot_download

    tmp = output_dir / "_hub"
    try:
        snapshot_download(repo, allow_patterns=[f"{path}/last/*"], local_dir=tmp)
    except Exception as e:  # repo or path missing, or no network
        print(f"no Hub checkpoint: {e.__class__.__name__}")
        return None
    src = tmp / path / "last"
    marker = read_marker(src) if src.is_dir() else None
    if not marker:
        return None
    dest = output_dir / f"checkpoint-{marker['global_step']}"
    if not dest.exists():
        shutil.copytree(src, dest)
    shutil.rmtree(tmp, ignore_errors=True)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="training config (see configs/sft_v2.yaml): model, data mix and LoRA settings",
    )
    ap.add_argument(
        "--stop-after-step",
        type=int,
        help="end the process right after the save at this step (recovery test; not part of "
        "the config, so a restarted run can resume)",
    )
    ap.add_argument(
        "--fresh-local",
        action="store_true",
        help="delete local checkpoints first, so resuming must come from the Hub (recovery test)",
    )
    args = ap.parse_args()
    cfg_bytes, cfg = load_config(args.config)
    m, d, t, img, hub = (
        cfg["model"],
        cfg["data"],
        cfg["train"],
        cfg.get("image", {}),
        cfg.get("hub", {}),
    )
    config_sha = sha256_bytes(cfg_bytes)
    if m["device"].startswith("cuda"):
        # One process trains on one GPU. With several visible GPUs the Trainer would wrap the model
        # in DataParallel, which does not work with a 4-bit model placed on a single device.
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    set_seed(t["seed"])
    with Run(
        cfg["stage"], config=cfg, config_sha256=config_sha, prompt_version=cfg["prompt"]
    ) as run:
        run.data["device"] = device_info(m["device"])
        pool = load_split(d["examples"], d["manifest"], d["split"])
        if d.get("train_ids"):  # an explicit mix, built and checked offline
            by_id = {e.example_id: e for e in pool}
            ids = Path(d["train_ids"]).read_text().split()
            missing = [i for i in ids if i not in by_id]
            if missing or len(set(ids)) != len(ids):
                raise SystemExit(f"train_ids: {len(missing)} not in the split, or duplicates")
            train = [by_id[i] for i in ids]
        else:
            train = select_sft(pool, **d["mix"], seed=t["seed"])
        checks = load_checks(d["checks"]) if d.get("checks") else None
        if checks is not None and (
            gap := [e.example_id for e in train if e.example_id not in checks]
        ):
            raise SystemExit(f"{len(gap)} training examples have no check text, e.g. {gap[:3]}")
        data_sha = ids_digest(train)
        if d.get("checks"):  # changed check texts must not resume an old checkpoint
            data_sha = sha256_bytes(
                (data_sha + sha256_bytes(Path(d["checks"]).read_bytes())).encode()
            )
        run.data["data"] = {
            "chart_summaries": d.get("chart_summaries"),
            "train_ids": d.get("train_ids"),
            "checks": d.get("checks"),
            "examples": len(train),
            "data_sha256": data_sha,
            "answerable": sum(e.answerable for e in train),
            "probes": sum(not e.answerable for e in train),
            "with_evidence": sum(bool(e.evidence) for e in train),
        }
        (run.dir / "train_ids.txt").write_text("\n".join(e.example_id for e in train) + "\n")

        if m.get("init_adapter"):  # continue training an existing adapter (SFT v4 from SFT v2)
            model, processor, info = load_adapter_for_training(
                m, m["init_adapter"], t["quantize_4bit"], m["device"]
            )
        else:
            model, processor, info = build_model(m, cfg["lora"], t["quantize_4bit"], m["device"])
        run.data["model"] = info
        print(json.dumps(info, indent=2))
        collator = Collator(
            processor,
            Path(d["images_root"]),
            t["max_length"],
            image_kwargs(img.get("min_tokens"), img.get("max_tokens")),
            cfg["prompt"],
            t.get("mask_unlabeled_evidence", True),
            summaries=load_summaries(d["chart_summaries"]) if d.get("chart_summaries") else None,
            checks=checks,
        )

        # Inspect one prepared batch: shapes and the exact supervised text.
        batch = collator(train[: t["per_device_batch_size"]])
        sup = [tok for tok in batch["labels"][0].tolist() if tok != IGNORE_INDEX]
        (run.dir / "batch_check.json").write_text(
            json.dumps(
                {
                    "shapes": {k: list(v.shape) for k, v in batch.items()},
                    "supervised_tokens_example0": len(sup),
                    "supervised_text_example0": processor.tokenizer.decode(sup),
                    "example_ids": [e.example_id for e in train[: t["per_device_batch_size"]]],
                },
                indent=2,
            )
            + "\n"
        )

        output_dir = Path(t["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.fresh_local:
            for old in output_dir.glob("checkpoint-*"):
                shutil.rmtree(old)
            print("deleted local checkpoints; resuming only from the Hub")
        resume = latest_local(output_dir)
        if resume is None and hub.get("repo"):
            resume = fetch_hub(hub["repo"], hub["path"], output_dir)
        if resume is not None:
            marker = read_marker(resume)
            if (marker["config_sha256"], marker["data_sha256"]) != (config_sha, data_sha):
                raise SystemExit(f"{resume} was made with a different config or data; not resuming")
            print(f"resuming from {resume} (step {marker['global_step']})")
        run.data["resumed_from"] = str(resume) if resume else None

        log_path = run.dir / "train_log.jsonl"

        class Hooks(TrainerCallback):
            def on_log(self, args_, state, control, logs=None, **kw):
                with log_path.open("a") as f:
                    f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

            def on_save(self, args_, state, control, **kw):
                ckpt = Path(args_.output_dir) / f"checkpoint-{state.global_step}"
                marker = checkpoint_marker(state.global_step, config_sha, data_sha)
                (ckpt / "COMPLETE.json").write_text(json.dumps(marker, indent=2) + "\n")
                if hub.get("repo"):
                    from huggingface_hub import HfApi

                    HfApi().upload_folder(
                        repo_id=hub["repo"],
                        folder_path=str(ckpt),
                        path_in_repo=f"{hub['path']}/last",
                        delete_patterns=["*"],
                        ignore_patterns=["README.md"],  # PEFT's placeholder card
                        commit_message=f"{cfg['stage']}: checkpoint at step {state.global_step}",
                    )
                stop = args.stop_after_step
                if stop and state.global_step >= stop:
                    print(f"stop_after_step={stop}: stopping after saving step {state.global_step}")
                    control.should_training_stop = True

        targs = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=t["per_device_batch_size"],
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
            gradient_checkpointing=False,  # enabled in build_model
            remove_unused_columns=False,
            dataloader_num_workers=t.get("dataloader_workers", 0),
            report_to=[],
            seed=t["seed"],
            optim=t.get("optim", "adamw_torch"),
            max_grad_norm=1.0,
        )
        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=ExampleDataset(train),
            data_collator=collator,
            callbacks=[Hooks()],
        )
        start = time.perf_counter()
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        run.data["train"] = {
            "global_step": trainer.state.global_step,
            "max_steps": trainer.state.max_steps,
            "train_loss": result.training_loss,
            "seconds": round(time.perf_counter() - start, 1),
            "stopped_early": bool(args.stop_after_step)
            and trainer.state.global_step < trainer.state.max_steps,
        }
        run.data["memory"] = peak_memory(m["device"])

        if trainer.state.global_step >= trainer.state.max_steps:
            adapter_dir = run.dir / "adapter"
            model.save_pretrained(adapter_dir)
            (adapter_dir / "README.md").unlink(missing_ok=True)  # PEFT's placeholder card
            (adapter_dir / "TRAINING.json").write_text(
                json.dumps(
                    {
                        "run_id": run.run_id,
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
            final = output_dir / "final_adapter"  # fixed path for follow-up evaluation
            shutil.rmtree(final, ignore_errors=True)
            shutil.copytree(adapter_dir, final)
            run.data["outputs"] = {"adapter": str(adapter_dir), "final_adapter": str(final)}
            if hub.get("repo"):
                from huggingface_hub import HfApi

                HfApi().upload_folder(
                    repo_id=hub["repo"],
                    folder_path=str(adapter_dir),
                    path_in_repo=f"adapters/{hub['path'].rsplit('/', 1)[-1]}",
                    commit_message=f"{cfg['stage']}: final adapter ({run.run_id})",
                )
    print(json.dumps(run.data.get("train", {}), indent=2))
    print(f"run: {run.dir}")


if __name__ == "__main__":
    main()
