"""Model loading, batched greedy generation and evaluation-set selection."""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from groundedqa.prompting import PROMPT_VERSION, messages
from groundedqa.schema import Example, read_examples


def load_split(examples_path: str | Path, manifest_path: str | Path, split: str) -> list[Example]:
    """Examples of one split, minus charts the manifest excludes for leakage."""
    with Path(manifest_path).open(encoding="utf-8") as f:
        excluded = {r["example_id"] for r in csv.DictReader(f) if r["exclude_reason"]}
    return [
        e for e in read_examples(examples_path) if e.split == split and e.example_id not in excluded
    ]


def slice_name(ex: Example) -> str:
    return f"probe:{ex.probe_category}" if ex.probe_category else ex.question_source


def select(examples: Iterable[Example], per_slice: int | None = None) -> list[Example]:
    """Deterministic selection: all examples, or `per_slice` evenly spaced from each slice."""
    examples = sorted(examples, key=lambda e: e.example_id)
    if per_slice is None:
        return examples
    groups: dict[str, list[Example]] = defaultdict(list)
    for e in examples:
        groups[slice_name(e)].append(e)
    out = []
    for name in sorted(groups):
        g = groups[name]
        step = max(1, len(g) // per_slice)
        out.extend(g[::step][:per_slice])
    return out


def load_model(
    model_id: str,
    revision: str,
    dtype: str,
    device: str,
    cache_dir: str | None,
    adapter: str | None = None,
):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        dtype
    ]
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, cache_dir=cache_dir)
    processor.tokenizer.padding_side = "left"  # batched generation continues from the right
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch_dtype,
        attn_implementation="sdpa",
        cache_dir=cache_dir,
    ).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)  # LoRA weights stay separate (not merged)
    model.eval()
    return model, processor


@dataclass
class Generation:
    example_id: str
    text: str
    batch_seconds: float
    batch_size: int
    prompt_tokens: int
    image_tokens: int
    output_tokens: int
    batch_preprocess_seconds: float
    processed_height: int
    processed_width: int


def generate(
    model,
    processor,
    batch: list[tuple[Example, object]],
    max_new_tokens: int,
    img_kwargs: dict | None = None,
    prompt: str = PROMPT_VERSION,
) -> list[Generation]:
    """Greedy decoding for a batch of (example, PIL image) pairs."""
    import torch

    prep_start = time.perf_counter()
    texts = [
        processor.apply_chat_template(
            messages(ex, with_target=False, prompt=prompt),
            tokenize=False,
            add_generation_prompt=True,
        )
        for ex, _ in batch
    ]
    inputs = processor(
        text=texts,
        images=[im for _, im in batch],
        return_tensors="pt",
        padding=True,
        **(img_kwargs or {}),
    ).to(model.device)
    image_processor = processor.image_processor
    tokens_per_merge = image_processor.merge_size**2
    grids = inputs["image_grid_thw"].tolist()
    patch = image_processor.patch_size
    start = time.perf_counter()
    prep_seconds = start - prep_start
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new = out[:, inputs["input_ids"].shape[1] :]
    pad = processor.tokenizer.pad_token_id
    results = []
    for i, (ex, _) in enumerate(batch):
        tokens = [t for t in new[i].tolist() if t != pad]
        frames, height, width = grids[i]
        results.append(
            Generation(
                example_id=ex.example_id,
                text=processor.tokenizer.decode(tokens, skip_special_tokens=True),
                batch_seconds=elapsed,
                batch_size=len(batch),
                prompt_tokens=int(inputs["attention_mask"][i].sum()),
                image_tokens=frames * height * width // tokens_per_merge,
                output_tokens=len(tokens),
                batch_preprocess_seconds=prep_seconds,
                processed_height=height * patch,
                processed_width=width * patch,
            )
        )
    return results
