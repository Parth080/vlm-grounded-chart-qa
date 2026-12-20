"""Modal app for this project: one app and one Volume, both named `vlm-grounded-chart-qa`.

Always run with the project's Modal profile; the app refuses any other:

    MODAL_PROFILE=parth-abhang uv run modal run modal_app.py --action prepare
    MODAL_PROFILE=parth-abhang uv run modal run --detach modal_app.py --action run \\
        --commands '[["scripts/evaluate.py", "--config", "configs/x.yaml"]]'

- `prepare` (CPU only): downloads the pinned ChartQA zip into the Volume, checks its digest,
  rebuilds the data, and checks the split manifest is byte-identical to the committed one.
- `run` (one T4): runs the given project scripts in order. Runs, checkpoints and the model cache
  live in the Volume and are committed every few minutes and at the end.

The container gets exactly the locked dependencies (uv.lock, `train` extra) and only the committed
src/, scripts/, configs/ and data/ directories; uncommitted changes stop the launch. Fetch outputs
with `modal volume get vlm-grounded-chart-qa artifacts/runs/<run_id> artifacts/runs/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import modal

APP = "vlm-grounded-chart-qa"
PROFILE = "parth-abhang"
VOL = "/vol"
REPO = "/root/repo"
HERE = Path(__file__).resolve().parent

CHARTQA_REPO = "ahmed-masry/ChartQA"
CHARTQA_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
CHARTQA_ZIP_SHA256 = "1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160"

GPU = "T4"  # the README's target GPU and Modal's cheapest; reported numbers come from it
GPU_TIMEOUT = 4 * 3600  # hard cap per job (seconds)

if modal.is_local() and os.environ.get("MODAL_PROFILE") != PROFILE:
    raise SystemExit(f"set MODAL_PROFILE={PROFILE}: this project runs only under that profile")

app = modal.App(APP)
volume = modal.Volume.from_name(APP, create_if_missing=True)

_SKIP = ["**/__pycache__", "**/*.pyc", "**/.DS_Store"]
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("unzip")
    .uv_sync(str(HERE), extras=["train"])
    .env(
        {
            "DATA_DIR": VOL,
            "HF_HOME": f"{VOL}/hf_home",
            "PYTHONPATH": f"{REPO}/src",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(HERE / "src", f"{REPO}/src", ignore=_SKIP)
    .add_local_dir(HERE / "scripts", f"{REPO}/scripts", ignore=_SKIP)
    .add_local_dir(HERE / "configs", f"{REPO}/configs", ignore=_SKIP)
    .add_local_dir(HERE / "data", f"{REPO}/data", ignore=_SKIP)
)


def _local_commit() -> str:
    """The commit being shipped; refuses a working tree with uncommitted changes."""
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout
    if status.strip():
        raise SystemExit("uncommitted changes: commit before running on Modal")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()


def _setup(commit: str) -> None:
    os.environ["GIT_COMMIT"] = commit
    artifacts = Path(VOL) / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    link = Path(REPO) / "artifacts"
    if not link.exists():
        link.symlink_to(artifacts)
    print(f"commit {commit}", flush=True)


def _sh(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=REPO)


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@app.function(image=image, volumes={VOL: volume}, cpu=4.0, memory=8192, timeout=3600)
def prepare(commit: str) -> None:
    """CPU only: fetch ChartQA into the Volume, rebuild the data, verify the split manifest."""
    _setup(commit)
    from huggingface_hub import hf_hub_download

    raw = Path(VOL) / "raw" / "chartqa"
    raw.mkdir(parents=True, exist_ok=True)
    zip_path = Path(
        hf_hub_download(
            CHARTQA_REPO,
            "ChartQA Dataset.zip",
            repo_type="dataset",
            revision=CHARTQA_REVISION,
            local_dir=raw,
        )
    )
    digest = _sha256(zip_path)
    if digest != CHARTQA_ZIP_SHA256:
        raise SystemExit(f"ChartQA zip digest mismatch: {digest}")
    if not (raw / "ChartQA Dataset").is_dir():
        _sh("unzip", "-q", "-o", str(zip_path), "-d", str(raw))
    rebuilt = Path("/tmp/manifests")
    _sh(
        shutil.which("python") or "python",
        "scripts/prepare_chartqa.py",
        "--root",
        str(raw / "ChartQA Dataset"),
        "--out",
        f"{VOL}/data/chartqa",
        "--manifests",
        str(rebuilt),
    )
    committed = Path(REPO) / "data/manifests/chartqa_splits.csv"
    if (rebuilt / "chartqa_splits.csv").read_bytes() != committed.read_bytes():
        raise SystemExit("rebuilt split manifest differs from the committed manifest")
    print("split manifest reproduced byte-for-byte", flush=True)
    volume.commit()


# The GPU is attached at launch (`run.with_options(gpu=GPU)`), not in the decorator, so the CPU-only
# `prepare` can run in a workspace that has no GPU access.
@app.function(image=image, volumes={VOL: volume}, cpu=2.0, memory=16384, timeout=GPU_TIMEOUT)
def run(commands_json: str, commit: str) -> None:
    """One T4: run project scripts in order; the Volume is committed every 5 minutes and at exit."""
    _setup(commit)
    if not (Path(VOL) / "data/chartqa/examples.jsonl").is_file():
        raise SystemExit("data missing in the Volume: run --action prepare first")
    _sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")
    stop = threading.Event()

    def commit_periodically() -> None:
        while not stop.wait(300):
            volume.commit()

    threading.Thread(target=commit_periodically, daemon=True).start()
    try:
        for command in json.loads(commands_json):
            _sh(shutil.which("python") or "python", *command)
    finally:
        stop.set()
        volume.commit()


@app.local_entrypoint()
def main(action: str, commands: str = "") -> None:
    commit = _local_commit()
    if action == "prepare":
        prepare.remote(commit)
    elif action == "run":
        if not commands:
            raise SystemExit("--commands is required for run")
        json.loads(commands)  # fail fast on malformed JSON
        run.with_options(gpu=GPU).remote(commands, commit)
    else:
        raise SystemExit(f"unknown action {action!r}; use prepare or run")
