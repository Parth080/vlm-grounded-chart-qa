"""Kaggle job entry point. `scripts/kaggle_submit.py` fills in the __PLACEHOLDERS__.

Steps: clone the committed code from its git bundle, install pinned libraries, download ChartQA
and verify its digest, rebuild the data and verify the split manifest is byte-identical to the
committed one, then run the job commands in order. Outputs land in
/kaggle/working/repo/artifacts/runs/.
"""

import glob
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

COMMANDS = __COMMANDS__  # noqa: F821  e.g. [["scripts/evaluate.py", "--config", "configs/x.yaml"]]
PIP_PINS = __PIP_PINS__  # noqa: F821  e.g. ["transformers==5.27.1", ...]
USE_HF_TOKEN = __USE_HF_TOKEN__  # noqa: F821  True only for jobs that write to the Hub
CHARTQA_REPO = "ahmed-masry/ChartQA"
CHARTQA_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
CHARTQA_ZIP_SHA256 = "1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160"

REPO = Path("/kaggle/working/repo")
RAW = Path("/tmp/raw/chartqa")  # matches ${DATA_DIR}/raw/chartqa with DATA_DIR=/tmp


def sh(*args: str, cwd: Path | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=cwd)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_hf_token() -> None:
    """Put the Hub token from the attached private dataset into this process's environment.

    The value is never printed, written under /kaggle/working (job output) or passed on a command
    line; child processes inherit it through the environment. Only the account name is logged.
    """
    files = glob.glob("/kaggle/input/**/hf.env", recursive=True)
    if len(files) != 1:
        raise SystemExit(f"expected one hf.env under /kaggle/input, found {len(files)}")
    values = {}
    for line in Path(files[0]).read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.lstrip().startswith("#"):
            values[key.strip().removeprefix("export ").strip()] = value.strip().strip("'\"")
    names = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")
    token = next((values[n] for n in names if values.get(n)), None)
    token = token or next((v for v in values.values() if v.startswith("hf_")), None)
    if not token:
        raise SystemExit(f"no Hub token found in hf.env (keys: {sorted(values)})")
    os.environ["HF_TOKEN"] = token
    from huggingface_hub import HfApi

    print("Hub token loaded for account:", HfApi().whoami()["name"], flush=True)


def main() -> None:
    os.environ.setdefault("DATA_DIR", "/tmp")  # configs refer to ${DATA_DIR}
    os.environ.setdefault("HF_HOME", "/tmp/hf_home")
    bundles = glob.glob("/kaggle/input/**/code.bundle", recursive=True)
    if len(bundles) != 1:
        sh("find", "/kaggle/input", "-maxdepth", "4")
        raise SystemExit(f"expected one code.bundle under /kaggle/input, found {bundles}")
    expected = (Path(bundles[0]).parent / "COMMIT").read_text().strip()
    if REPO.exists():
        shutil.rmtree(REPO)
    sh("git", "clone", "-q", bundles[0], str(REPO))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    if commit != expected:
        raise SystemExit(f"checked out {commit}, expected {expected}")
    print("code commit:", commit, flush=True)

    sh(sys.executable, "-m", "pip", "install", "-q", *PIP_PINS)
    sh(
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--no-deps",
        "--ignore-requires-python",
        "-e",
        str(REPO),
    )
    sh("nvidia-smi")

    if USE_HF_TOKEN:
        load_hf_token()
    from huggingface_hub import hf_hub_download

    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = Path(
        hf_hub_download(
            CHARTQA_REPO,
            "ChartQA Dataset.zip",
            repo_type="dataset",
            revision=CHARTQA_REVISION,
            local_dir=RAW,
        )
    )
    digest = sha256(zip_path)
    if digest != CHARTQA_ZIP_SHA256:
        raise SystemExit(f"ChartQA zip digest mismatch: {digest}")
    sh("unzip", "-q", "-o", str(zip_path), "-d", str(RAW))

    rebuilt = Path("/tmp/manifests")
    sh(
        sys.executable,
        "scripts/prepare_chartqa.py",
        "--root",
        str(RAW / "ChartQA Dataset"),
        "--out",
        "/tmp/data/chartqa",
        "--manifests",
        str(rebuilt),
        cwd=REPO,
    )
    committed = REPO / "data/manifests/chartqa_splits.csv"
    if (rebuilt / "chartqa_splits.csv").read_bytes() != committed.read_bytes():
        raise SystemExit("rebuilt split manifest differs from the committed manifest")
    print("split manifest reproduced byte-for-byte", flush=True)

    for command in COMMANDS:
        sh(sys.executable, *command, cwd=REPO)


if __name__ == "__main__":
    main()
