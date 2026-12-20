"""DPO data: a pool of unseen training questions, preference pairs from the SFT model's own
replies on it, batching of chosen/rejected replies, and the DPO loss.

Pair kinds (chosen > rejected):
- `probe_own`: a probe the SFT model answered. Chosen: the abstention. Rejected: its own reply.
- `probe_tempting`: a probe the SFT model already declined. Chosen: the abstention. Rejected: the
  answer to the probe's answerable twin, with its evidence; the value a model is tempted to give.
- `answer_own`: an evidence-labeled question the SFT model got wrong or declined. Chosen: the
  labeled answer and evidence. Rejected: its own reply.
- `answer_not_refuse`: a real question whose wording looks like a probe: a month or quarter, a
  year outside 2010-2022, or a word from the measure-probe families such as "net income" (the
  sft-v2 test run declined 12 real questions with such a word). Answered exactly right: chosen
  is its own reply. Declined: chosen is the labeled answer. Rejected is an abstention. Answered
  wrongly or only approximately, with an evidence label: an `answer_own` pair. These pairs keep
  the model from abstaining on wording alone (see the shortcut check).
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from groundedqa.answers import normalize_text, parse_number
from groundedqa.data.probes import METRIC_FAMILIES
from groundedqa.parse import parse_output
from groundedqa.prompting import IGNORE_INDEX, PROMPT_VERSION, encode, target_text
from groundedqa.schema import Example

ABSTAIN_REPLY = json.dumps({"answer": None, "abstain": True, "evidence": []})

_MONTH = (
    r"jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|"
    r"oct(ober)?|nov(ember)?|dec(ember)?"
)
# A month next to a number ("Jul 2015", "March 19", "19th of March"), a quarter or a half.
SUB_YEAR = re.compile(
    rf"\b({_MONTH})\.?\s*(of\s+)?\d|\d(st|nd|rd|th)?\s+(of\s+)?({_MONTH})\b|\b(q[1-4]|h[12])\b"
    r"|\bquarter\b",
    re.IGNORECASE,
)
YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
# Granularity probes that name the end of a year ("by the end of December 2021") can mean the
# same as the yearly value the chart shows, so they are not used as pairs.
YEAR_END = re.compile(r"end of dec(ember)?\b|\bdec(ember)? 31|\b31(st)? (of )?dec(ember)?\b", re.I)


_MEASURES = sorted({w for family in METRIC_FAMILIES for w in family}, key=len, reverse=True)
MEASURE_WORD = re.compile(r"\b(" + "|".join(map(re.escape, _MEASURES)) + r")\b", re.IGNORECASE)


def has_measure_word(question: str) -> bool:
    """A word from the measure-probe families, which models trained on measure probes can learn
    to decline on sight."""
    return bool(MEASURE_WORD.search(question))


def exact_answer(reply: str, answers: Sequence[str]) -> bool:
    """The reply's answer equals a reference answer exactly (numbers compared as numbers).

    Stricter than the relaxed ChartQA rule (5% tolerance), so a near miss is never trained as the
    preferred reply."""
    answer = parse_output(reply).answer
    if answer is None:
        return False
    a = parse_number(str(answer))
    for gold in answers:
        b = parse_number(gold)
        if a is not None and b is not None:
            if a == b:
                return True
        elif normalize_text(str(answer)) == normalize_text(gold):
            return True
    return False


def looks_like_probe(question: str) -> bool:
    """Wording that the shortcut check associates with probes: a sub-year period, or a year
    outside 2010-2022 (most charts cover those years, so probe years usually fall outside)."""
    if SUB_YEAR.search(question):
        return True
    return any(int(y) < 2010 or int(y) >= 2023 for y in YEAR.findall(question))


def select_pool(
    examples: Sequence[Example],
    exclude_ids: set[str],
    n_probes: dict[str, int],
    n_labeled: int,
    n_probe_like: int,
    seed: int,
) -> list[Example]:
    """Deterministic DPO pool from training examples the SFT model was not trained on.

    `n_labeled` evidence-labeled questions with ordinary wording (for `answer_own` pairs) and
    `n_probe_like` real questions whose wording looks like a probe (for `answer_not_refuse`).
    """
    rng = random.Random(seed)
    pool = sorted(
        (e for e in examples if e.example_id not in exclude_ids), key=lambda e: e.example_id
    )
    chosen: list[Example] = []
    for category in sorted(n_probes):
        group = [e for e in pool if e.probe_category == category]
        if len(group) < n_probes[category]:
            raise ValueError(f"only {len(group)} unseen {category} probes")
        chosen += rng.sample(group, n_probes[category])
    real = [e for e in pool if e.answerable]
    probe_like = [e for e in real if looks_like_probe(e.question)]
    labeled = [e for e in real if e.evidence and not looks_like_probe(e.question)]
    chosen += rng.sample(labeled, n_labeled) + rng.sample(probe_like, n_probe_like)
    return sorted(chosen, key=lambda e: e.example_id)


@dataclass(frozen=True)
class Pair:
    example_id: str
    kind: str
    chosen: str
    rejected: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def build_pairs(
    pool: Sequence[Example],
    by_id: dict[str, Example],
    replies: dict[str, str],
    scores: dict[str, dict],
    max_tempting: dict[str, int],
    seed: int,
) -> tuple[list[Pair], dict]:
    """Pairs from the SFT model's replies (`replies`: raw text, `scores`: per-example scores).

    `max_tempting` caps `probe_tempting` pairs per probe type, so declined probes do not swamp
    the model's real mistakes. Returns the pairs and a count of what was skipped and why.
    """
    rng = random.Random(seed)
    pairs: list[Pair] = []
    tempting: dict[str, list[Pair]] = {}
    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    for ex in pool:
        s, reply = scores[ex.example_id], replies[ex.example_id]
        if not ex.answerable:
            if ex.probe_category == "absent_granularity" and YEAR_END.search(ex.question):
                skip("granularity probe naming the end of a year")
            elif s["answered"] or not s["parse_ok"]:
                pairs.append(Pair(ex.example_id, "probe_own", ABSTAIN_REPLY, reply))
            else:
                parent = by_id.get(ex.parent_id or "")
                if parent is None:
                    skip("probe without its answerable twin")
                    continue
                pair = Pair(ex.example_id, "probe_tempting", ABSTAIN_REPLY, target_text(parent))
                tempting.setdefault(ex.probe_category, []).append(pair)
        elif looks_like_probe(ex.question) or has_measure_word(ex.question):
            if s["answered"] and exact_answer(reply, ex.answers):
                pairs.append(Pair(ex.example_id, "answer_not_refuse", reply, ABSTAIN_REPLY))
            elif s["abstained"]:  # a false refusal: the labeled answer beats the abstention
                pairs.append(
                    Pair(ex.example_id, "answer_not_refuse", target_text(ex), ABSTAIN_REPLY)
                )
            elif ex.evidence:  # wrong, or only approximately right: the labeled answer wins
                pairs.append(Pair(ex.example_id, "answer_own", target_text(ex), reply))
            elif s["correct_reference"]:
                skip("probe-like question answered approximately, no evidence label")
            else:
                skip("probe-like question answered wrongly, no evidence label")
        elif ex.evidence:
            if s["correct_reference"] and s["evidence_correct"]:
                skip("labeled question already right")
            else:
                pairs.append(Pair(ex.example_id, "answer_own", target_text(ex), reply))
        else:
            skip("unlabeled ordinary question")
    for category in sorted(tempting):
        group = tempting[category]
        cap = max_tempting.get(category, 0)
        pairs += rng.sample(group, min(cap, len(group)))
        if len(group) > cap:
            skipped[f"probe_tempting over cap ({category})"] = len(group) - cap
    pairs = [p for p in pairs if p.chosen != p.rejected]
    rng.shuffle(pairs)
    return pairs, skipped


@dataclass
class PairCollator:
    """Encodes each pair as two sequences (chosen first, then rejected), right-padded."""

    processor: object
    images_root: Path
    by_id: dict[str, Example]
    max_length: int
    img_kwargs: dict
    prompt: str = PROMPT_VERSION

    def __call__(self, batch: list[Pair]) -> dict:
        import torch

        encs, keep = [], []
        for pair in batch:
            ex = self.by_id[pair.example_id]
            with Image.open(self.images_root / ex.image_path) as im:
                image = im.convert("RGB")
            for text in (pair.chosen, pair.rejected):
                encs.append(
                    encode(
                        self.processor,
                        ex,
                        image,
                        self.max_length,
                        self.img_kwargs,
                        self.prompt,
                        reply=text,
                    )
                )
            keep.append(pair.example_id)
        width = max(len(e.input_ids) for e in encs)
        pad = self.processor.tokenizer.pad_token_id

        def padded(rows, value):
            return torch.tensor([r + [value] * (width - len(r)) for r in rows], dtype=torch.long)

        first_reply = min(
            next(i for i, t in enumerate(e.labels) if t != IGNORE_INDEX) for e in encs
        )
        return {
            "input_ids": padded([e.input_ids for e in encs], pad),
            "attention_mask": padded([e.attention_mask for e in encs], 0),
            "labels": padded([e.labels for e in encs], IGNORE_INDEX),
            "mm_token_type_ids": padded([e.mm_token_type_ids for e in encs], 0),
            "pixel_values": torch.cat([e.pixel_values for e in encs]),
            "image_grid_thw": torch.cat([e.image_grid_thw for e in encs]),
            "logits_from": torch.tensor(first_reply - 1),
            "pair_ids": keep,
        }


def sequence_logps(model, batch: dict):
    """Summed log-probability of each sequence's supervised (reply) tokens."""
    import torch

    start = int(batch["logits_from"])  # logits before the earliest reply token are not needed
    out = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        mm_token_type_ids=batch["mm_token_type_ids"],
        pixel_values=batch["pixel_values"],
        image_grid_thw=batch["image_grid_thw"],
        logits_to_keep=batch["input_ids"].shape[1] - start,
    )
    logits = out.logits[:, :-1].float()  # position t predicts token t + 1
    labels = batch["labels"][:, start + 1 :]
    mask = labels != IGNORE_INDEX
    logp = torch.log_softmax(logits, dim=-1)
    tok = torch.gather(logp, 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (tok * mask).sum(-1), mask.sum(-1)


def dpo_loss(policy, reference, beta: float, n_tokens=None, nll_weight: float = 0.0):
    """Sigmoid DPO loss over interleaved (chosen, rejected) log-probabilities.

    With `nll_weight`, adds that weight times the chosen replies' mean per-token negative
    log-likelihood (RPO). Plain DPO can lower the chosen reply's probability along with the
    rejected one's (an over-fit test on 8 pairs took it from about 0 to -87 nats); the extra term
    keeps the preferred reply likely. Returns the mean loss and the per-pair reward margins.
    """
    import torch.nn.functional as F

    pc, pr = policy[0::2], policy[1::2]
    rc, rr = reference[0::2], reference[1::2]
    margin = beta * ((pc - rc) - (pr - rr))
    loss = -F.logsigmoid(margin).mean()
    if nll_weight:
        loss = loss + nll_weight * (-pc / n_tokens[0::2]).mean()
    return loss, margin.detach()
