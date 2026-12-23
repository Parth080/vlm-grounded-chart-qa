"""Sync everything the project creates to its Hugging Face repo (one repo for model and data).

    uv run python scripts/sync_hf.py --repo USER/vlm-grounded-chart-qa \
        --card PATH_TO_MODEL_CARD --notes PATH_TO_RUN_NOTES [--dry-run]

Uploads:
    README.md        repo card (from --card)
    data/            probes, evidence labels, split manifest, audit, data card
    data/dpo/        DPO pool, preference pairs and their summaries (from data/dpo/)
    data/charts/     chart descriptions (prompt/v4 replies start with them)
    data/heldout/    varied written unanswerable questions (val and test only)
    data/eval/       ID lists for targeted evaluations
    reviews/         manual review records (from data/reviews/)
    runs/<run_id>/   every run in artifacts/runs with a status in --notes
    runs/INDEX.md    run status table
    adapters/{sft,dpo,grpo}/ one selected run per category, marked with `publish_as` in --notes

Remote files under data/, reviews/ and runs/ that no longer exist locally are removed. A run
without a status note stops the sync, so nothing is uploaded unlabeled. Files are checked for
local absolute paths and credentials before upload.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import yaml

from groundedqa.hf_export import export_data

STAGING = Path("artifacts/hf_repo")
FORBIDDEN = re.compile(r"KGAT_[A-Za-z0-9]+|hf_[A-Za-z0-9]{20,}|/Users/[^/\s\"']+")
ADAPTER_CATEGORIES = {"sft", "dpo", "grpo"}


def build(runs_dir: Path, notes_path: Path, card_path: Path) -> list[str]:
    card = card_path.read_bytes()
    notes = yaml.safe_load(notes_path.read_text()) or {}
    runs = sorted(p.name for p in runs_dir.iterdir() if (p / "run.json").is_file())
    missing = [r for r in runs if r not in notes]
    if missing:
        raise SystemExit(f"runs without a status in {notes_path}: {missing}")

    adapters: dict[str, str] = {}
    for run_id in runs:
        note = notes[run_id]
        category = note.get("publish_as")
        if category is None:
            continue
        if category not in ADAPTER_CATEGORIES or category in adapters:
            raise SystemExit(f"invalid or duplicate adapter category for {run_id}: {category}")
        if note["status"] != "result" or not (runs_dir / run_id / "adapter").is_dir():
            raise SystemExit(f"selected adapter is unavailable for {run_id}")
        adapters[category] = run_id

    shutil.rmtree(STAGING, ignore_errors=True)
    STAGING.mkdir(parents=True)
    (STAGING / "README.md").write_bytes(card)
    counts = export_data(
        Path("artifacts/data/chartqa/examples.jsonl"), Path("data/manifests"), STAGING / "data"
    )
    shutil.copytree("data/reviews", STAGING / "reviews")
    for extra in ("dpo", "charts", "heldout", "eval", "checks", "written"):
        if Path("data", extra).is_dir():
            shutil.copytree(Path("data", extra), STAGING / "data" / extra)

    rows = ["| Run | Stage | Status | Commit | Note |", "|---|---|---|---|---|"]
    for run_id in runs:
        shutil.copytree(
            runs_dir / run_id, STAGING / "runs" / run_id, ignore=shutil.ignore_patterns("adapter")
        )
        meta = json.loads((runs_dir / run_id / "run.json").read_text())
        commit = (meta.get("git") or {}).get("commit") or ""
        dirty = " (uncommitted changes)" if (meta.get("git") or {}).get("dirty") else ""
        n = notes[run_id]
        rows.append(
            f"| `{run_id}` | {meta.get('stage', '')} | {n['status']} | "
            f"`{commit[:8]}`{dirty} | {n['note']} |"
        )
    for category, run_id in adapters.items():
        shutil.copytree(runs_dir / run_id / "adapter", STAGING / "adapters" / category)
    (STAGING / "runs" / "INDEX.md").write_text(
        "# Runs\n\nStatus: **current** is the run behind the committed artifacts; **superseded** "
        "runs used an earlier version of the pipeline; **pipeline-check** runs test the code path "
        "and are not results; **failed** runs stopped on an error that was then fixed; "
        "**result** runs back reported numbers.\n\n" + "\n".join(rows) + "\n"
    )
    print(f"staged: {counts}, {len(runs)} runs, adapters: {adapters}")
    return runs


def scan() -> None:
    bad = []
    for path in STAGING.rglob("*"):
        if path.is_file() and path.suffix in {".json", ".jsonl", ".md", ".csv", ".yaml", ".txt"}:
            for m in FORBIDDEN.finditer(path.read_text(errors="ignore")):
                bad.append(f"{path.relative_to(STAGING)}: {m.group(0)[:12]}…")
    if bad:
        raise SystemExit("refusing to upload; sensitive strings found:\n" + "\n".join(bad[:20]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="target Hugging Face repo id, as owner/name")
    ap.add_argument(
        "--runs",
        type=Path,
        default=Path("artifacts/runs"),
        help="local run directories to upload",
    )
    ap.add_argument("--notes", type=Path, required=True, help="local run status notes in YAML")
    ap.add_argument("--card", type=Path, required=True, help="local model card in Markdown")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="list what would be uploaded and run the privacy scan, without uploading",
    )
    args = ap.parse_args()

    build(args.runs, args.notes, args.card)
    scan()
    if args.dry_run:
        print(f"dry run: staged in {STAGING}, nothing uploaded")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(
        repo_id=args.repo,
        repo_type="model",
        folder_path=str(STAGING),
        commit_message="Sync data, reviews and runs",
        delete_patterns=["data/**", "reviews/**", "runs/**"],
    )
    info = api.model_info(args.repo)
    n_files = len(info.siblings)
    print(f"synced https://huggingface.co/{args.repo} (private={info.private}, files={n_files})")


if __name__ == "__main__":
    main()
