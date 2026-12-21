"""Run one short, private vLLM or SGLang compatibility benchmark on the existing T4 volume."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

from groundedqa.serving import ADAPTER_NAME, server_command, wait_for_server

APP = "vlm-grounded-chart-qa"
ROOT = Path(__file__).resolve().parent
REPO = Path("/root/repo")
VOLUME = Path("/vol")
IMAGES = {"vllm": "vllm/vllm-openai:v0.35.0", "sglang": "lmsysorg/sglang:v1.0.0"}
ENGINE = os.environ.get("GROUNDEDQA_SERVE_ENGINE", "vllm")

if modal.is_local():
    from groundedqa.localenv import load_dotenv, required

    load_dotenv(ROOT / ".env")
    profile = required("GROUNDEDQA_MODAL_PROFILE", "the Modal profile this project runs under")
    if os.environ.get("MODAL_PROFILE") != profile:
        raise SystemExit("MODAL_PROFILE must match GROUNDEDQA_MODAL_PROFILE")

app = modal.App(APP)
volume = modal.Volume.from_name(APP)
image = (
    modal.Image.from_registry(
        IMAGES[ENGINE],
        add_python="3.12",
        setup_dockerfile_commands=["ENV PATH=/usr/local/bin:$PATH"],
    )
    .entrypoint([])
    .pip_install("numpy", "pyyaml")
    .env(
        {
            "PYTHONPATH": str(REPO / "src"),
            "DATA_DIR": str(VOLUME),
            "HF_HOME": str(VOLUME / "hf_home"),
            "HF_HUB_OFFLINE": "1",
            "GROUNDEDQA_SERVE_ENGINE": ENGINE,
        }
    )
    .add_local_dir(ROOT / "src", str(REPO / "src"), ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(ROOT / "scripts/benchmark_serving.py", str(REPO / "benchmark_serving.py"))
    .add_local_dir(ROOT / "configs", str(REPO / "configs"))
    .add_local_dir(ROOT / "data/manifests", str(REPO / "data/manifests"))
)


def run_benchmark(engine: str, config_path: str, commit: str) -> None:
    from groundedqa.config import load_config
    from groundedqa.runs import Run, sha256_bytes

    os.chdir(REPO)
    os.environ["GIT_COMMIT"] = commit
    artifacts = REPO / "artifacts"
    if not artifacts.exists():
        artifacts.symlink_to(VOLUME / "artifacts")
    raw, config = load_config(Path(config_path))
    if not Path(config["model"]["adapter"]).is_dir():
        raise FileNotFoundError("the adapter must be in the project volume")
    with Run(
        f"compat-{engine}",
        image=IMAGES[engine],
        config_sha256=sha256_bytes(raw),
    ) as run:
        cmd = server_command(engine, config)
        native_command = shutil.which(cmd[0])
        if not native_command:
            raise FileNotFoundError(f"{cmd[0]} is not on the registry image PATH")
        cmd[0] = native_command
        run.data["version"] = IMAGES[engine].rsplit(":v", 1)[-1]
        client_model = (
            f"{config['model']['id']}:{ADAPTER_NAME}" if engine == "sglang" else ADAPTER_NAME
        )
        run.data["server_command"] = cmd
        run.data["client_model"] = client_model
        with (run.dir / "server.log").open("w") as log:
            server = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            stop = threading.Event()
            memory = []

            def sample_memory() -> None:
                while not stop.is_set():
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=3,
                        check=False,
                    )
                    if result.returncode == 0:
                        memory.append(int(result.stdout.splitlines()[0]))
                    stop.wait(1)

            sampler = threading.Thread(target=sample_memory, daemon=True)
            sampler.start()
            try:
                started = time.perf_counter()
                wait_for_server(server, timeout=150)
                run.data["startup_seconds"] = time.perf_counter() - started
                subprocess.run(
                    [
                        sys.executable,
                        "benchmark_serving.py",
                        "--config",
                        config_path,
                        "--engine",
                        engine,
                        "--model",
                        client_model,
                        "--per-slice",
                        "1",
                        "--timeout",
                        "60",
                    ],
                    timeout=500,
                    check=True,
                )
            finally:
                stop.set()
                sampler.join(timeout=4)
                if server.poll() is None:
                    os.killpg(server.pid, signal.SIGTERM)
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid, signal.SIGKILL)
                        server.wait(timeout=3)
                run.data["peak_device_mib"] = max(memory, default=None)
                print(f"run: {run.dir}", flush=True)


@app.function(
    image=image, volumes={str(VOLUME): volume}, gpu="T4", cpu=2.0, memory=16384, timeout=900
)
def benchmark(engine: str, config_path: str, commit: str) -> None:
    try:
        run_benchmark(engine, config_path, commit)
    finally:
        volume.commit()


@app.local_entrypoint()
def main(config: str) -> None:
    if subprocess.check_output(["git", "status", "--porcelain"], text=True, cwd=ROOT).strip():
        raise SystemExit("commit the code before running on Modal")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/modal_budget.py"), "check", "--job-hours", "0.25"],
        check=True,
        cwd=ROOT,
    )
    benchmark.remote(ENGINE, config, commit)
