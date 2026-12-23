"""Run manifests: one `artifacts/runs/<run_id>/run.json` per pipeline run."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

PACKAGES = ("groundedqa", "datasets", "pillow", "torch", "transformers", "trl", "peft")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_state(cwd: str | Path = ".") -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
            ).stdout.strip()
        except FileNotFoundError:  # no git program (e.g. a slim container image)
            return ""

    commit = run("rev-parse", "HEAD") or None
    if commit is None and os.environ.get("GIT_COMMIT"):
        # Remote containers get a committed tree without .git; the launcher passes the commit.
        return {"commit": os.environ["GIT_COMMIT"], "dirty": False, "source": "GIT_COMMIT"}
    return {"commit": commit, "dirty": bool(run("status", "--porcelain"))}


def package_versions() -> dict[str, str | None]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


class Run:
    """Collects run metadata and writes it on `finish`, with status `completed` or `failed`."""

    def __init__(self, stage: str, root: str | Path = "artifacts/runs", **settings) -> None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stage}-{stamp}"
        self.dir = Path(root) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.data: dict = {
            "run_id": self.run_id,
            "stage": stage,
            "status": "running",
            "started_at": _now(),
            "command": [Path(sys.executable).name, *sys.argv],
            "settings": settings,
            "git": git_state(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
            "inputs": {},
            "outputs": {},
            "counts": {},
        }

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is not None:
            self.data["error"] = f"{exc_type.__name__}: {exc}"
        self.finish("failed" if exc is not None else "completed")

    def finish(self, status: str) -> Path:
        import resource  # Unix only, and not needed until a run ends.

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux, bytes on macOS
        self.data["host_peak_rss_gb"] = round(
            rss / (2**30 if sys.platform == "darwin" else 2**20), 2
        )
        self.data["status"] = status
        self.data["finished_at"] = _now()
        path = self.dir / "run.json"
        path.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n")
        return path


def device_info(device: str) -> dict:
    """Accelerator details for the run manifest (CUDA name, capability, memory, versions)."""
    import torch

    info = {"device": device, "torch": torch.__version__}
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.device(device).index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "name": props.name,
                "capability": ".".join(map(str, torch.cuda.get_device_capability(idx))),
                "total_memory_gb": round(props.total_memory / 2**30, 2),
                "device_count": torch.cuda.device_count(),
                "cuda": torch.version.cuda,
                "bf16_supported": torch.cuda.is_bf16_supported(),
            }
        )
    elif device == "mps":
        info["name"] = "Apple MPS"
    return info


def peak_memory(device: str) -> dict:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        return {
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        }
    return {}
