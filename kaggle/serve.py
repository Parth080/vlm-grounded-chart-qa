"""Run both chart serving checks sequentially on the first visible Kaggle T4."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

CODE_ARCHIVE = "__CODE_ARCHIVE__"
COMMIT = "__COMMIT__"
HF_REVISION = "__HF_REVISION__"
INPUT_URL = "__INPUT_URL__"
INPUT_DIGEST = "__INPUT_DIGEST__"
REPO = "Parth0124/vlm-grounded-chart-qa"
WORK = Path("/kaggle/working")
DATA = Path("/tmp/groundedqa-serving")
CONFIG = "configs/sft_v2_test.yaml"
ENGINES = ("vllm", "sglang")
ZIP_DIGEST = "1bf310e5a51101681495c4a24f4f29d22c4f70b52df24e2e4feb0d79cae3c160"


def fetch_private_inputs(hf_hub_download) -> None:
    if INPUT_URL.startswith("https://"):
        archive = DATA / "inputs.zip"
        try:
            with urlopen(INPUT_URL, timeout=60) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target)
        except URLError:
            raise RuntimeError("could not download the expiring private input bundle") from None
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != INPUT_DIGEST:
                raise RuntimeError("input bundle digest differs from the pinned source")
        with ZipFile(archive) as bundle:
            bundle.extractall(DATA)
        archive.unlink()
        return

    files = list(Path("/kaggle/input").rglob("hf.env"))
    if len(files) != 1:
        raise RuntimeError("expected one attached private Hugging Face credential file")
    values = (
        line.partition("=")[2].strip().strip("'\"") for line in files[0].read_text().splitlines()
    )
    token = next((value for value in values if value.startswith("hf_")), None)
    if not token:
        raise RuntimeError("the attached Hugging Face credential file has no token")

    from huggingface_hub import HfApi

    has_named_adapter = HfApi().file_exists(
        REPO, "adapters/sft/adapter_config.json", revision=HF_REVISION, token=token
    )
    adapter_folder = "sft" if has_named_adapter else "sft-v2"
    local_adapter = "artifacts/checkpoints/sft-v2/final_adapter"
    private_inputs = {
        "data/serving/chartqa-smoke-v1.jsonl": "data/chartqa/examples.jsonl",
        **{
            f"adapters/{adapter_folder}/{name}": f"{local_adapter}/{name}"
            for name in ("adapter_config.json", "adapter_model.safetensors")
        },
    }
    for remote, local in private_inputs.items():
        path = DATA / local
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(hf_hub_download(REPO, remote, revision=HF_REVISION, token=token))


def fetch_inputs() -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    fetch_private_inputs(hf_hub_download)
    snapshot_download(
        "Qwen/Qwen3-VL-2B-Instruct",
        revision="89644892e4d85e24eaac8bacfd4f463576704203",
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        token=False,
    )
    archive = hf_hub_download(
        "ahmed-masry/ChartQA",
        "ChartQA Dataset.zip",
        repo_type="dataset",
        revision="af8b6f5c08c95085271561c2a3f9d15f2b5a9031",
        token=False,
    )
    with open(archive, "rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ZIP_DIGEST:
            raise RuntimeError("ChartQA archive digest differs from the pinned source")
    examples = list(
        map(json.loads, (DATA / "data/chartqa/examples.jsonl").read_text().splitlines())
    )
    if len({row["example_id"] for row in examples}) != 9:
        raise RuntimeError("expected nine distinct serving examples")
    with ZipFile(archive) as charts:
        for row in examples:
            image = f"ChartQA Dataset/{row['image_path']}"
            contents = charts.read(image)
            if hashlib.sha256(contents).hexdigest() != row["image_sha256"]:
                raise RuntimeError(f"ChartQA image digest changed for {row['example_id']}")
            path = DATA / "raw/chartqa" / image
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents)
    manifest = Path("data/manifests/chartqa_splits.csv")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "example_id,exclude_reason\n" + "".join(f"{e['example_id']},\n" for e in examples)
    )
    print("Verified the nine held-out inputs and their source charts", flush=True)


def install(uv: str, root: Path, engine: str, version: str, cuda: str, log) -> Path:
    env = {key: value for key, value in os.environ.items() if key != "UV_SYSTEM_PYTHON"}
    # SGLang's outlines-core dependency publishes Linux wheels through Python 3.12.
    subprocess.run(
        [uv, "venv", "--python", "3.12", str(root)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
        timeout=180,
    )
    python = root / "bin/python"
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--torch-backend",
            cuda,
            f"{engine}=={version}",
        ],
        env={**env, "UV_NO_CACHE": "1"},
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
        timeout=720,
    )
    return python


def cuda_linker_directory(root: Path) -> Path:
    """Expose the active driver under the name the FlashInfer linker expects."""
    ctypes.CDLL("libcuda.so.1")
    mapped = Path("/proc/self/maps").read_text().splitlines()
    loaded = next((line.rsplit(maxsplit=1)[-1] for line in mapped if "/libcuda.so." in line), None)
    if not loaded:
        raise RuntimeError("could not locate the active CUDA driver library")
    directory = root / "cuda-linker"
    directory.mkdir()
    (directory / "libcuda.so").symlink_to(Path(loaded).resolve(strict=True))
    return directory


def benchmark(engine: str, version: str, cuda: str, driver: str, uv: str, inputs) -> None:
    from groundedqa.config import load_config
    from groundedqa.runs import Run, sha256_bytes
    from groundedqa.serving import ADAPTER_NAME, server_command, sglang_adapter, wait_for_server

    raw, config = load_config(Path(CONFIG))
    run = Run(
        f"compat-{engine}",
        engine=engine,
        version=version,
        provider="Kaggle",
        cuda_backend=cuda,
        driver=driver,
        inputs_revision=HF_REVISION,
        config_sha256=sha256_bytes(raw),
    )
    print(f"run: {run.dir}", flush=True)
    try:
        with run, tempfile.TemporaryDirectory(prefix=f"{engine}-", dir=DATA) as root:
            run.data["phase"] = "install"
            with (run.dir / "install.log").open("w") as log:
                python = install(uv, Path(root), engine, version, cuda, log)
            print(f"Installed {engine} {version}", flush=True)
            run.data["phase"] = "input verification"
            inputs.result(timeout=300)
            if engine == "sglang":
                adapter = sglang_adapter(Path(config["model"]["adapter"]), Path(root) / "adapter")
                config["model"]["adapter"] = str(adapter)
            command = server_command(engine, config, engine_version=version)
            command[0] = str(python.with_name(engine))
            if engine == "sglang":
                command = [
                    str(python),
                    "-m",
                    "sglang.launch_server",
                    "--model-path",
                    *command[2:],
                    "--skip-server-warmup",
                    "--sampling-backend",
                    "pytorch",
                ]
            client_model = (
                ADAPTER_NAME if engine == "vllm" else f"{config['model']['id']}:{ADAPTER_NAME}"
            )
            run.data.update(server_command=command, client_model=client_model, phase="startup")
            env = {
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "PATH": f"{python.parent}:{os.environ['PATH']}",
            }
            if engine == "sglang":
                linker = str(cuda_linker_directory(Path(root)))
                env["LIBRARY_PATH"] = os.pathsep.join(
                    filter(None, (linker, env.get("LIBRARY_PATH")))
                )
            with (run.dir / "server.log").open("w") as log:
                start = time.monotonic()
                process = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
                )
                try:
                    wait_for_server(process, timeout=180)
                    run.data.update(startup_seconds=time.monotonic() - start, phase="requests")
                    print(f"{engine} is ready for chart requests", flush=True)
                    subprocess.run(
                        [
                            sys.executable,
                            "scripts/benchmark_serving.py",
                            "--config",
                            CONFIG,
                            "--engine",
                            engine,
                            "--model",
                            client_model,
                            "--per-slice",
                            "1",
                            "--timeout",
                            "60",
                            "--warmup-timeout",
                            "240" if engine == "sglang" else "60",
                        ],
                        check=True,
                        timeout=480 if engine == "sglang" else 360,
                    )
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=5)
    except Exception as error:
        print(f"{engine} {version} stopped during {run.data['phase']}: {error}", flush=True)


def main() -> None:
    os.chdir(WORK)
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / "code.zip"
    archive.write_bytes(base64.b64decode(CODE_ARCHIVE))
    with ZipFile(archive) as code:
        code.extractall(WORK)
    os.environ.update(
        DATA_DIR=str(DATA),
        CUDA_VISIBLE_DEVICES="0",
        GIT_COMMIT=COMMIT,
        HF_HOME=str(DATA / "hf"),
        PYTHONPATH=str(WORK / "src"),
    )
    sys.path.insert(0, os.environ["PYTHONPATH"])
    driver, name = (
        subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=driver_version,name", "--format=csv,noheader"],
            text=True,
        )
        .strip()
        .split(", ", 1)
    )
    if "T4" not in name:
        raise RuntimeError(f"expected a T4, received {name}")
    print(f"Using one {name} with driver {driver}", flush=True)
    major = int(driver.split(".")[0])
    versions = (
        [("vllm", "0.34.0", "cu130"), ("sglang", "1.0.0", "cu130")]
        if major >= 580
        else [("vllm", "0.32.0", "cu129"), ("sglang", "0.5.10", "cu129")]
        if major >= 575
        else [("vllm", "0.28.0", "cu128"), ("sglang", "0.5.9", "cu128")]
    )
    uv = shutil.which("uv")
    if uv is None:
        tools = DATA / "tools"
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", str(tools), "uv"], check=True
        )
        uv = str(tools / "bin/uv")
    with ThreadPoolExecutor(max_workers=1) as executor:
        inputs = executor.submit(fetch_inputs)
        for engine, version, cuda in versions:
            if engine in ENGINES:
                benchmark(engine, version, cuda, driver, uv, inputs)


if __name__ == "__main__":
    main()
