"""Benchmark a running chart model through its OpenAI-compatible streaming endpoint."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from groundedqa.config import load_config
from groundedqa.inference import load_split, select
from groundedqa.metrics import score_example, summarize_by_slice
from groundedqa.parse import parse_output
from groundedqa.prompting import PROMPT_VERSION, user_message
from groundedqa.runs import Run, sha256_bytes
from groundedqa.schema import Prediction


def payload(example, path: Path, prompt: str, model: str, max_tokens: int) -> bytes:
    image = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = mimetypes.guess_type(path)[0] or "image/png"
    message = user_message(example.question, prompt)
    data_url = f"data:{mime};base64,{image}"
    message["content"][0] = {"type": "image_url", "image_url": {"url": data_url}}
    return json.dumps(
        {
            "model": model,
            "messages": [message],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()


def completion(url: str, data: bytes, timeout: float) -> dict:
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    pieces, first, usage = [], None, {}
    started = time.perf_counter()
    with urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            event = line[5:].strip()
            if event == b"[DONE]":
                break
            chunk = json.loads(event)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    if first is None:
                        first = time.perf_counter() - started
                    pieces.append(text)
    if first is None:
        raise ValueError("the server returned no text")
    return {
        "text": "".join(pieces),
        "first_token_seconds": first,
        "total_seconds": time.perf_counter() - started,
        "usage": usage,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="config naming the examples and prompt to send",
    )
    ap.add_argument(
        "--engine",
        required=True,
        choices=("vllm", "sglang"),
        help="which server is already running at --url; recorded in the results",
    )
    ap.add_argument("--model", required=True, help="model or adapter name registered with the API")
    ap.add_argument(
        "--url",
        default="http://127.0.0.1:30000/v1/chat/completions",
        help="OpenAI-compatible chat completions endpoint of the running server",
    )
    ap.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[1, 4],
        help="in-flight request counts to measure, one pass each",
    )
    ap.add_argument(
        "--per-slice",
        type=int,
        default=2,
        help="questions drawn from each evaluation slice",
    )
    ap.add_argument("--timeout", type=float, default=90, help="seconds per timed request")
    ap.add_argument("--warmup-timeout", type=float, help="timeout for the untimed first request")
    args = ap.parse_args()
    warmup_timeout = args.timeout if args.warmup_timeout is None else args.warmup_timeout
    if min(*args.concurrency, args.per_slice, args.timeout, warmup_timeout) <= 0:
        ap.error("concurrency, examples per slice and timeout must be positive")

    raw, cfg = load_config(args.config)
    d = cfg["data"]
    examples = select(load_split(d["examples"], d["manifest"], d["split"]), args.per_slice)
    if not examples:
        ap.error("no examples selected")
    root = Path(d["images_root"])
    prompt = cfg.get("prompt", PROMPT_VERSION)
    requests = [
        payload(ex, root / ex.image_path, prompt, args.model, cfg["generation"]["max_new_tokens"])
        for ex in examples
    ]

    def send(request):
        return completion(args.url, request, args.timeout)

    with Run(
        f"serve-{args.engine}", model=args.model, config_sha256=sha256_bytes(raw), prompt=prompt
    ) as run:
        # Warm the model with a real image before measuring. Keep payload encoding outside timing.
        completion(args.url, requests[0], warmup_timeout)
        print("The untimed chart warm-up completed", flush=True)
        summary = []
        for workers in dict.fromkeys(args.concurrency):
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                replies = list(pool.map(send, requests))
            elapsed = time.perf_counter() - started
            scores = []
            for ex, reply in zip(examples, replies, strict=True):
                parsed = parse_output(reply["text"])
                prediction = Prediction(
                    example_id=ex.example_id,
                    run_id=run.run_id,
                    raw_text=reply["text"],
                    parse_ok=parsed.parse_ok,
                    parse_mode=parsed.mode,
                    abstain=parsed.abstain,
                    answer=parsed.answer,
                    evidence=parsed.evidence,
                    error=parsed.error,
                    match=parsed.match,
                )
                scores.append(score_example(ex, prediction))
                reply["example_id"] = ex.example_id
            with (run.dir / f"requests-c{workers}.jsonl").open("w") as f:
                f.writelines(json.dumps(reply) + "\n" for reply in replies)
            ttft = [reply["first_token_seconds"] for reply in replies]
            complete = [reply["total_seconds"] for reply in replies]
            tokens = [reply["usage"].get("completion_tokens") for reply in replies]
            summary.append(
                {
                    "concurrency": workers,
                    "examples": len(examples),
                    "wall_seconds": elapsed,
                    "requests_per_second": len(examples) / elapsed,
                    "p50_first_token_seconds": float(np.median(ttft)),
                    "p95_total_seconds": float(np.quantile(complete, 0.95)),
                    "output_tokens_per_second": sum(tokens) / elapsed
                    if None not in tokens
                    else None,
                    "quality": summarize_by_slice(scores),
                }
            )
        metrics = run.dir / "metrics.json"
        metrics.write_text(json.dumps(summary, indent=2) + "\n")
        run.data["outputs"] = {"metrics": str(metrics)}
        print(f"run: {run.dir}")


if __name__ == "__main__":
    main()
