"""Server commands and startup checks for the private chart serving benchmark."""

from __future__ import annotations

import subprocess
import time
from urllib.error import URLError
from urllib.request import urlopen

PORT = "30000"
ADAPTER_NAME = "chart-adapter"


def server_command(engine: str, config: dict, *, engine_version: str = "1.0.0") -> list[str]:
    model = config["model"]
    common = [
        "--revision",
        model["revision"],
        "--host",
        "127.0.0.1",
        "--port",
        PORT,
        "--dtype",
        "float16",
        "--enable-lora",
    ]
    lora = f"{ADAPTER_NAME}={model['adapter']}"
    if engine == "vllm":
        return [
            "vllm",
            "serve",
            model["id"],
            *common,
            "--lora-modules",
            lora,
            "--max-lora-rank",
            "16",
            "--max-model-len",
            "3072",
            "--max-num-seqs",
            "4",
            "--gpu-memory-utilization",
            "0.85",
            "--enforce-eager",
            "--limit-mm-per-prompt",
            '{"image":1,"video":0}',
        ]
    graph_flags = (
        ["--disable-cuda-graph"]
        if engine_version.startswith("0.")
        else ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    )
    return [
        "sglang",
        "serve",
        model["id"],
        *common,
        "--lora-paths",
        lora,
        "--max-lora-rank",
        "16",
        "--context-length",
        "3072",
        "--max-running-requests",
        "4",
        "--mem-fraction-static",
        "0.8",
        *graph_flags,
        "--attention-backend",
        "torch_native",
        "--lora-backend",
        "torch_native",
    ]


def wait_for_server(process: subprocess.Popen, timeout: float) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with status {process.returncode} before startup")
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2):
                return
        except (URLError, TimeoutError):
            time.sleep(2)
    raise TimeoutError(f"server did not start within {timeout} seconds")
