"""Run a job on a Kaggle GPU: upload the committed code as a private dataset, push a private
script kernel that runs it, and fetch outputs when it finishes.

    uv run python scripts/kaggle_submit.py submit --user USER --job eval-smoke \\
        --config configs/kaggle_eval_smoke.yaml
    uv run python scripts/kaggle_submit.py status --user USER --job eval-smoke
    uv run python scripts/kaggle_submit.py fetch  --user USER --job eval-smoke

Credentials come from the environment or a local .env (KAGGLE_API_TOKEN, or KAGGLE_API_KEY
holding the same token; KAGGLE_HF_TOKEN_DATASET names the private dataset used by --hf-token).
The working tree must be clean, so a run always maps to a commit.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from groundedqa.localenv import load_dotenv, required

PREFIX = "vlm-adapters"
CODE_DATASET = f"{PREFIX}-code"
STAGING = Path("artifacts/kaggle")
# Libraries installed on Kaggle at the versions used locally. Torch stays as Kaggle ships it;
# training jobs add their libraries with --extra (kept out of evaluation jobs so pip cannot
# replace Kaggle's CUDA build of torch to satisfy them).
PINNED = ("transformers", "accelerate", "pyyaml", "huggingface-hub")


def load_credentials() -> None:
    load_dotenv()
    if "KAGGLE_API_TOKEN" not in os.environ and "KAGGLE_API_KEY" in os.environ:
        os.environ["KAGGLE_API_TOKEN"] = os.environ["KAGGLE_API_KEY"]


def kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
    return subprocess.run([exe, *args], capture_output=True, text=True, check=check)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def token_dataset() -> str:
    """Slug of the user's private dataset holding hf.env; attached only with --hf-token."""
    return required("KAGGLE_HF_TOKEN_DATASET", "the private Kaggle dataset holding hf.env")


def check_token_dataset_private(user: str) -> None:
    """Refuse to attach the Hub token unless its dataset is private. Never reads its contents."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    name = token_dataset()

    api = KaggleApi()
    api.authenticate()
    found = [
        d
        for d in api.dataset_list(mine=True, search=name)
        if str(getattr(d, "ref", "")) == f"{user}/{name}"
    ]
    if len(found) != 1 or getattr(found[0], "is_private", None) is not True:
        raise SystemExit(f"{user}/{name} must exist and be private; not attaching it")


def upload_code(user: str) -> str:
    if git("status", "--porcelain"):
        raise SystemExit("working tree has uncommitted changes; commit before submitting")
    commit = git("rev-parse", "HEAD")
    folder = STAGING / "code"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    # A git bundle is one file that Kaggle does not unpack (it extracts .zip/.tar.gz uploads),
    # and cloning it checks out the exact commit.
    subprocess.run(["git", "bundle", "create", str(folder / "code.bundle"), "HEAD"], check=True)
    (folder / "COMMIT").write_text(commit + "\n")
    meta = {"title": CODE_DATASET, "id": f"{user}/{CODE_DATASET}", "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))

    exists = kaggle("datasets", "status", f"{user}/{CODE_DATASET}", check=False).returncode == 0
    if exists:
        kaggle("datasets", "version", "-p", str(folder), "-m", f"commit {commit[:12]}", "-q")
    else:
        kaggle("datasets", "create", "-p", str(folder), "-q")  # private by default
    for _ in range(60):
        status = kaggle("datasets", "status", f"{user}/{CODE_DATASET}", check=False).stdout
        if "ready" in status.lower():
            break
        time.sleep(10)
    else:
        raise SystemExit(f"code dataset not ready: {status}")
    print(f"code dataset ready at commit {commit[:12]}")
    return commit


def push_kernel(
    user: str,
    job: str,
    commands: list[list[str]],
    timeout: int,
    extra: tuple[str, ...] = (),
    hf_token: bool = False,
) -> None:
    folder = STAGING / f"kernel-{job}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    # An extra given as "name==version" is used as is (e.g. Linux-only packages absent locally).
    pins = [p if "==" in p else f"{p}=={metadata.version(p)}" for p in (*PINNED, *extra)]
    runner = Path("kaggle/runner.py").read_text()
    runner = (
        runner.replace("__COMMANDS__", json.dumps(commands))
        .replace("__PIP_PINS__", json.dumps(pins))
        .replace("__USE_HF_TOKEN__", repr(hf_token))
    )
    (folder / "runner.py").write_text(runner)
    slug = f"{PREFIX}-{job}"
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{user}/{CODE_DATASET}"]
        + ([f"{user}/{token_dataset()}"] if hf_token else []),
        "machine_shape": "NvidiaTeslaT4",
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    out = kaggle(
        "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4", "-t", str(timeout)
    )
    text = (out.stdout + out.stderr).strip()
    print(text)
    if "successfully pushed" not in text.lower():
        raise SystemExit(f"kernel push failed: {text}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "action",
        choices=["submit", "status", "fetch"],
        help="submit a kernel, poll its status, or download its outputs",
    )
    ap.add_argument("--user", required=True, help="Kaggle username")
    ap.add_argument("--job", required=True, help="short job name, e.g. eval-smoke")
    ap.add_argument("--config", nargs="+", help="config(s) for --script, run in order (submit)")
    ap.add_argument(
        "--script",
        default="scripts/evaluate.py",
        help="repository script the kernel runs",
    )
    ap.add_argument("--timeout", type=int, default=3 * 3600, help="kernel time limit, seconds")
    ap.add_argument("--extra", nargs="*", default=[], help="extra pinned libraries, e.g. peft trl")
    ap.add_argument(
        "--commands-json",
        help='full command list, e.g. [["scripts/train_sft.py", "--config", "c"]]',
    )
    ap.add_argument(
        "--hf-token",
        action="store_true",
        help="attach the private Hub token dataset (write access)",
    )
    args = ap.parse_args()
    load_credentials()
    kernel = f"{args.user}/{PREFIX}-{args.job}"

    if args.action == "submit":
        if args.commands_json:
            commands = json.loads(args.commands_json)
        elif args.config:
            commands = [[args.script, "--config", c] for c in args.config]
        else:
            raise SystemExit("--config or --commands-json is required for submit")
        if args.hf_token:
            check_token_dataset_private(args.user)
        upload_code(args.user)
        push_kernel(args.user, args.job, commands, args.timeout, tuple(args.extra), args.hf_token)
    elif args.action == "status":
        print(kaggle("kernels", "status", kernel).stdout.strip())
    else:
        dest = Path("artifacts/kaggle_outputs") / args.job
        dest.mkdir(parents=True, exist_ok=True)
        print(kaggle("kernels", "output", kernel, "-p", str(dest), "-o").stdout.strip()[-2000:])
        print(f"outputs in {dest}")


if __name__ == "__main__":
    main()
