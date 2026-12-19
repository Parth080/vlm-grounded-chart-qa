"""Kaggle job entry point. `scripts/kaggle_submit.py` fills in the __PLACEHOLDERS__.

Steps: unpack the committed code, install pinned libraries, download ChartQA and verify its
digest, rebuild the data and verify the split manifest is byte-identical to the committed one,
then run the job command. Outputs land in /kaggle/working/repo/artifacts/runs/.
"""

import glob
import hashlib
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

COMMAND = __COMMAND__  # noqa: F821  e.g. ["scripts/evaluate.py", "--config", "configs/x.yaml"]
PIP_PINS = __PIP_PINS__  # noqa: F821  e.g. ["transformers==5.27.1", ...]
CHARTQA_REPO = "ahmed-masry/ChartQA"
CHARTQA_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
CHARTQA_ZIP_SHA256 = "1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160"

REPO = Path("/kaggle/working/repo")
RAW = Path("/tmp/chartqa")


def sh(*args: str, cwd: Path | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=cwd)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    archives = glob.glob("/kaggle/input/**/code.tar.gz", recursive=True)
    if len(archives) != 1:
        raise SystemExit(f"expected one code.tar.gz under /kaggle/input, found {archives}")
    if REPO.exists():
        shutil.rmtree(REPO)
    REPO.mkdir(parents=True)
    with tarfile.open(archives[0]) as tar:
        tar.extractall(REPO, filter="data")
    print("code commit:", (Path(archives[0]).parent / "COMMIT").read_text().strip(), flush=True)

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

    sh(sys.executable, *COMMAND, cwd=REPO)


if __name__ == "__main__":
    main()
