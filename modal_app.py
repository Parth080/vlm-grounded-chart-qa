"""Modal app for this project: one app and one Volume, both named `vlm-grounded-chart-qa`.

Set GROUNDEDQA_MODAL_PROFILE (the Modal profile to use) and GROUNDEDQA_MODAL_CAP_USD (monthly
spending cap) in the environment or a local, gitignored .env. The app refuses any other profile:

    MODAL_PROFILE=<profile> uv run modal run modal_app.py --action upload
    MODAL_PROFILE=<profile> uv run modal run --detach modal_app.py --action run --hours 1.5 \\
        --commands '[["scripts/evaluate.py", "--config", "configs/x.yaml"]]'

- `upload` (runs on this machine, no Modal compute): copies the locally prepared examples file and
  the chart images into the Volume. Data is prepared on the laptop with scripts/prepare_chartqa.py;
  Modal is used only for GPU work.
- `run` (function `t4_job`, one T4): runs the given project scripts in order. Runs,
  checkpoints and the model cache live in the Volume, committed every 2 minutes and at the end.
  `--hours` is the expected run time: the launch is refused if the workspace's spend this month
  plus this job would pass the cap (scripts/modal_budget.py). Start `modal_budget.py watch`
  alongside it to stop the app if spend reaches the cap while it runs.

The container gets exactly the locked dependencies (uv.lock, `train` extra) and only the committed
src/, scripts/, configs/ and data/ directories; uncommitted changes stop the launch. Fetch outputs
with `modal volume get vlm-grounded-chart-qa artifacts/runs/<run_id> artifacts/runs/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import modal

APP = "vlm-grounded-chart-qa"
VOL = "/vol"
REPO = "/root/repo"
HERE = Path(__file__).resolve().parent


GPU = "T4"  # the README's target GPU and Modal's cheapest; reported numbers come from it
GPU_TIMEOUT = 4 * 3600  # hard cap per job (seconds)

if modal.is_local():
    from groundedqa.localenv import load_dotenv, required

    load_dotenv(HERE / ".env")
    _profile = required("GROUNDEDQA_MODAL_PROFILE", "the Modal profile this project runs under")
    if os.environ.get("MODAL_PROFILE") != _profile:
        raise SystemExit("MODAL_PROFILE must match GROUNDEDQA_MODAL_PROFILE: refusing to run")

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
            # Variable image sizes fragment the CUDA cache: the T4 smoke run reserved 14.3 GB of
            # 14.6 GB while using at most 7.8 GB. Expandable segments reduce that fragmentation.
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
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


def _run_commands(
    commands: list[list[str]], progress: Path, commit_volume: Callable[[], None]
) -> None:
    completed = int(progress.read_text()) if progress.is_file() else 0
    progress.parent.mkdir(parents=True, exist_ok=True)
    for number, command in enumerate(commands, start=1):
        if number <= completed:
            print(f"Skipping completed command {number}", flush=True)
            continue
        _sh(shutil.which("python") or "python", *command)
        temporary = progress.with_suffix(".tmp")
        temporary.write_text(str(number))
        temporary.replace(progress)
        commit_volume()


@app.function(
    image=image, volumes={VOL: volume}, gpu=GPU, cpu=2.0, memory=16384, timeout=GPU_TIMEOUT
)
def t4_job(commands_json: str, commit: str, job_id: str) -> None:
    """One T4: run project scripts in order; the Volume is committed every 2 minutes and at exit."""
    _setup(commit)
    os.environ["GROUNDEDQA_MODAL_JOB_ID"] = job_id
    if not (Path(VOL) / "data/chartqa/examples.jsonl").is_file():
        raise SystemExit("data missing in the Volume: run --action upload first")
    _sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")
    stop = threading.Event()
    commit_lock = threading.Lock()

    def commit_volume() -> None:
        with commit_lock:
            volume.commit()

    def commit_periodically() -> None:
        while not stop.wait(120):  # a preempted container loses at most ~2 minutes
            commit_volume()

    threading.Thread(target=commit_periodically, daemon=True).start()
    progress = Path(VOL) / "artifacts" / "modal-jobs" / f"{job_id}.txt"
    try:
        _run_commands(json.loads(commands_json), progress, commit_volume)
    finally:
        stop.set()
        commit_volume()


LOCAL_EXAMPLES = HERE / "artifacts/data/chartqa/examples.jsonl"
LOCAL_IMAGES = HERE / "artifacts/raw/chartqa/ChartQA Dataset"


def upload_data(images: bool = True) -> None:
    """Copy the laptop-prepared examples and, unless `images` is false, the chart images."""
    if not LOCAL_EXAMPLES.is_file():
        raise SystemExit("prepare the data locally first: scripts/prepare_chartqa.py")
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(LOCAL_EXAMPLES), "data/chartqa/examples.jsonl")
        for split in ("train", "val", "test") if images else ():
            src = LOCAL_IMAGES / split / "png"
            batch.put_directory(str(src), f"raw/chartqa/ChartQA Dataset/{split}/png")
            print(f"queued {split}: {sum(1 for _ in src.glob('*.png'))} images", flush=True)
    print("upload complete", flush=True)


@app.local_entrypoint()
def main(action: str, commands: str = "", hours: float = 0.0) -> None:
    if action in ("upload", "upload-examples"):
        upload_data(images=action == "upload")
        return
    commit = _local_commit()
    if action == "run":
        if not commands:
            raise SystemExit("--commands is required for run")
        json.loads(commands)  # fail fast on malformed JSON
        if hours <= 0:
            raise SystemExit("--hours (expected run time) is required for run")
        budget_script = str(HERE / "scripts/modal_budget.py")
        budget = subprocess.run([sys.executable, budget_script, "check", "--job-hours", str(hours)])
        if budget.returncode != 0:
            raise SystemExit("launch refused by the budget check")
        t4_job.remote(commands, commit, uuid4().hex)
    else:
        raise SystemExit(f"unknown action {action!r}; use upload, upload-examples or run")
