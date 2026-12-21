"""SFT data selection, batching, LoRA/QLoRA model setup and resumable checkpoints."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from groundedqa.prompting import IGNORE_INDEX, PROMPT_VERSION, encode
from groundedqa.schema import Example

# LoRA targets: every linear layer of the language model. The vision encoder and the merger that
# projects image features into the language model stay frozen.
LANGUAGE_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def select_sft(
    examples: Sequence[Example],
    n_probes: int | dict[str, int],
    n_labeled: int,
    n_human: int,
    n_unlabeled: int,
    seed: int,
) -> list[Example]:
    """Deterministic SFT mix from one split.

    Probes are drawn first and their parents always join the evidence-labeled group, so the
    model sees each unanswerable question next to its answerable twin. `n_probes` is a total, or
    a count per probe category (so that one common category cannot dominate). Remaining quotas are
    filled from human-written questions without labels and machine questions without labels.
    """
    rng = random.Random(seed)
    by_id = {e.example_id: e for e in examples}
    pool = sorted(examples, key=lambda e: e.example_id)
    probes = [e for e in pool if e.probe_category]
    labeled = [e for e in pool if e.answerable and e.evidence]
    human = [e for e in pool if e.answerable and not e.evidence and e.question_source == "human"]
    machine = [
        e for e in pool if e.answerable and not e.evidence and e.question_source == "machine"
    ]

    if isinstance(n_probes, dict):
        chosen_probes = []
        for category in sorted(n_probes):
            pool_c = [p for p in probes if p.probe_category == category]
            chosen_probes += rng.sample(pool_c, min(n_probes[category], len(pool_c)))
    else:
        chosen_probes = rng.sample(probes, min(n_probes, len(probes)))
    parents = sorted({p.parent_id for p in chosen_probes if p.parent_id in by_id})
    chosen_labeled = [by_id[i] for i in parents]
    if len(chosen_labeled) < n_labeled:
        taken = set(parents)
        rest = [e for e in labeled if e.example_id not in taken]
        chosen_labeled += rng.sample(rest, min(n_labeled - len(chosen_labeled), len(rest)))
    chosen = (
        chosen_probes
        + chosen_labeled
        + rng.sample(human, min(n_human, len(human)))
        + rng.sample(machine, min(n_unlabeled, len(machine)))
    )
    rng.shuffle(chosen)
    return chosen


def ids_digest(examples: Sequence[Example]) -> str:
    """Identity of a training set: SHA-256 of its sorted example IDs."""
    return hashlib.sha256("\n".join(sorted(e.example_id for e in examples)).encode()).hexdigest()


class ExampleDataset:
    def __init__(self, examples: Sequence[Example]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> Example:
        return self.examples[i]


@dataclass
class Collator:
    """Encodes examples with answer-only labels and right-pads them into a batch."""

    processor: object
    images_root: Path
    max_length: int
    img_kwargs: dict
    prompt: str = PROMPT_VERSION
    mask_unlabeled_evidence: bool = True
    summaries: dict[str, str] | None = None  # chart descriptions, for prompt/v4 targets
    checks: dict[str, dict] | None = None  # "needs" and "chart_has" by example, for prompt/v5

    def __call__(self, batch: list[Example]) -> dict:
        import torch

        encs = []
        for ex in batch:
            with Image.open(self.images_root / ex.image_path) as im:
                encs.append(
                    encode(
                        self.processor,
                        ex,
                        im.convert("RGB"),
                        self.max_length,
                        self.img_kwargs,
                        self.prompt,
                        self.mask_unlabeled_evidence,
                        chart=self.summaries[ex.source_id] if self.summaries else None,
                        check=self.checks[ex.example_id] if self.checks else None,
                    )
                )
        width = max(len(e.input_ids) for e in encs)
        pad = self.processor.tokenizer.pad_token_id

        def padded(rows, value):
            return torch.tensor([r + [value] * (width - len(r)) for r in rows], dtype=torch.long)

        return {
            "input_ids": padded([e.input_ids for e in encs], pad),
            "attention_mask": padded([e.attention_mask for e in encs], 0),
            "labels": padded([e.labels for e in encs], IGNORE_INDEX),
            "mm_token_type_ids": padded([e.mm_token_type_ids for e in encs], 0),
            "pixel_values": torch.cat([e.pixel_values for e in encs]),
            "image_grid_thw": torch.cat([e.image_grid_thw for e in encs]),
        }


def _load_base(model_cfg: dict, quantize: bool, device: str):
    """The base model prepared for LoRA training (4-bit NF4 when `quantize`), and its processor."""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        model_cfg["dtype"]
    ]
    processor = AutoProcessor.from_pretrained(
        model_cfg["id"], revision=model_cfg["revision"], cache_dir=model_cfg.get("cache_dir")
    )
    kwargs = {}
    if quantize:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(
        model_cfg["id"],
        revision=model_cfg["revision"],
        dtype=dtype,
        attn_implementation="sdpa",
        cache_dir=model_cfg.get("cache_dir"),
        **kwargs,
    )
    if not quantize:
        model = model.to(device)
    model.config.use_cache = False
    if quantize:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model, processor


def build_model(model_cfg: dict, lora_cfg: dict, quantize: bool, device: str):
    """Load the base model (4-bit NF4 when `quantize`) and attach new LoRA adapters.

    Returns (model, processor, info) where info lists the resolved target modules, trainable
    and total parameter counts, and which parts stay frozen.
    """
    from peft import LoraConfig, get_peft_model

    model, processor = _load_base(model_cfg, quantize, device)
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg.get("target_modules", LANGUAGE_TARGETS),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    return model, processor, _model_info(model, quantize)


def load_adapter_for_training(model_cfg: dict, adapter: str | Path, quantize: bool, device: str):
    """Load the base model and an existing LoRA adapter, with the adapter trainable (DPO and
    GRPO continue from the SFT adapter). Returns (model, processor, info)."""
    from peft import PeftModel

    model, processor = _load_base(model_cfg, quantize, device)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    info = _model_info(model, quantize)
    info["initial_adapter"] = str(adapter)
    return model, processor, info


def _model_info(model, quantize: bool) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    targets = sorted(
        n.removeprefix("base_model.model.")
        for n, m in model.named_modules()
        if hasattr(m, "lora_A") and n.endswith(("_proj", "qkv", "fc1", "fc2"))
    )
    vision_trainable = sum(
        p.numel() for n, p in model.named_parameters() if p.requires_grad and ".visual." in n
    )
    return {
        "quantized_4bit": quantize,
        "target_module_count": len(targets),
        "target_modules_first_last": [targets[0], targets[-1]] if targets else [],
        "target_module_kinds": sorted({t.rsplit(".", 1)[-1] for t in targets}),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100 * trainable / total, 4),
        "vision_trainable_params": vision_trainable,
        "frozen": ["vision encoder", "vision-to-language merger", "embeddings", "lm_head"],
    }


def checkpoint_marker(step: int, config_sha256: str, data_sha256: str) -> dict:
    return {"global_step": step, "config_sha256": config_sha256, "data_sha256": data_sha256}


def read_marker(checkpoint_dir: Path) -> dict | None:
    path = checkpoint_dir / "COMPLETE.json"
    return json.loads(path.read_text()) if path.is_file() else None
