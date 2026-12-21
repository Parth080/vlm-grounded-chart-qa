"""Server commands and startup checks for the private chart serving benchmark."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

PORT = "30000"
ADAPTER_NAME = "chart-adapter"


def sglang_adapter(adapter: Path, destination: Path) -> Path:
    """List the stored language projections explicitly for SGLang's LoRA loader."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    targets = config["target_modules"]
    if not isinstance(targets, str) or targets in ("all", "all-linear"):
        return adapter
    if config["base_model_name_or_path"] != "Qwen/Qwen3-VL-2B-Instruct":
        raise ValueError("explicit LoRA targets are only verified here for Qwen3-VL-2B")

    weights = adapter / "adapter_model.safetensors"
    with weights.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        tensors = json.loads(handle.read(header_size))
    tensors.pop("__metadata__", None)
    if not tensors or config.get("modules_to_save"):
        raise ValueError("expected a language-only adapter containing LoRA tensors")
    projections = set()
    for name in tensors:
        module, factor, parameter = name.rsplit(".", 2)
        if (
            ".language_model.layers." not in module
            or not re.fullmatch(targets, module)
            or factor not in ("lora_A", "lora_B")
            or parameter != "weight"
        ):
            raise ValueError(f"unexpected tensor in the SGLang adapter: {name}")
        projections.add(module.rsplit(".", 1)[-1])

    destination.mkdir()
    config["target_modules"] = sorted(projections)
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (destination / weights.name).symlink_to(weights.resolve())
    return destination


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
