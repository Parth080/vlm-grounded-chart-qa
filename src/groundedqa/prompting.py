"""Chat prompts, training targets and tokenization with answer-only labels.

One user turn holds exactly one image followed by the instruction and question; the assistant
turn holds the JSON reply defined in `groundedqa.parse`. Training supervises only the assistant
reply and its end-of-turn token. Sequences are never truncated: an example longer than the
limit raises an error, because cutting would drop image tokens or the answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from groundedqa.schema import Example

IGNORE_INDEX = -100

INSTRUCTION_V1 = (
    "Answer the question using only the chart. Reply with one JSON object and nothing else.\n"
    'If the chart shows the answer: {"answer": "<answer>", "abstain": false, "evidence": '
    '[{"series": "<series, or empty if the chart has one series>", "category": "<category>", '
    '"value": "<value as shown>"}]}\n'
    "List in evidence the chart values the answer is read from; use an empty list if the answer "
    "is not read from specific values.\n"
    'If the chart does not show the information needed: {"answer": null, "abstain": true, '
    '"evidence": []}\n'
    "Question: "
)

# v2 describes each key in words: v1's <placeholder> template was copied verbatim as the answer
# in 79 of 3,012 baseline test replies, and it left unclear which label goes in which key. v2 also
# asks for one line and at most four evidence items: untrained replies often listed every mark of a
# chart and ran past the token limit.
_FIELDS = (
    '"answer": the answer as a short string, or null if the chart does not show the information '
    "needed.\n"
    '"abstain": true if the chart does not show the information needed, otherwise false.\n'
    '"evidence": a list of at most four chart values the answer is read from. Each item is an '
    'object with "series" (the legend entry the value belongs to, or an empty string if the chart '
    'has a single series), "category" (the label of the bar, point, slice or row, such as a year '
    'or a country) and "value" (the value as printed on the chart). Use an empty list when '
    "abstaining or when the answer is not read from specific values.\n"
)
INSTRUCTION_V2 = (
    "Answer the question using only the chart. Reply with a single JSON object on one line, with "
    "exactly three keys and nothing else.\n" + _FIELDS + "Question: "
)
# v3 adds one example of each reply shape, with values from an imaginary chart.
INSTRUCTION_V3 = (
    "Answer the question using only the chart. Reply with a single JSON object on one line, with "
    "exactly three keys and nothing else.\n"
    + _FIELDS
    + "Example for an imaginary chart of yearly sales: "
    '{"answer": "8.4", "abstain": false, "evidence": [{"series": "", "category": "2016", '
    '"value": "8.4"}]}\n'
    'Example when the chart does not show what is asked: {"answer": null, "abstain": true, '
    '"evidence": []}\n'
    "Question: "
)

# v4 ("look first") asks the model to state what the chart shows before it answers, so the
# decision to answer or abstain is a comparison between the question and its own description.
INSTRUCTION_V4 = (
    "Answer the question using only the chart. Reply with a single JSON object on one line, with "
    "exactly four keys and nothing else.\n"
    '"chart": first, what the chart shows: its measure and unit (or title), its categories or '
    "years, and its series if there are several.\n"
    + _FIELDS
    + "Example for an imaginary chart of yearly sales: "
    '{"chart": "Sales in million U.S. dollars; 2012-2018", "answer": "8.4", "abstain": false, '
    '"evidence": [{"series": "", "category": "2016", "value": "8.4"}]}\n'
    "Example for the same chart when asked about 2021: "
    '{"chart": "Sales in million U.S. dollars; 2012-2018", "answer": null, "abstain": true, '
    '"evidence": []}\n'
    "Question: "
)

# v5 ("check first") makes the comparison explicit: what the question needs, what the chart has,
# and whether they match, before the answer. SFT v3 showed that a chart description alone did not
# drive the decision (it described charts correctly, then answered anyway).
INSTRUCTION_V5 = (
    "Answer the question using only the chart. Reply with a single JSON object on one line, with "
    "exactly six keys and nothing else.\n"
    '"needs": first, the information the question asks for, in a few words.\n'
    '"chart_has": what the chart shows: its measure and unit (or title), its categories or '
    "years, and its series if there are several.\n"
    '"match": true if the chart shows what "needs" asks for, otherwise false.\n'
    + _FIELDS
    + "Example for an imaginary chart of yearly sales: "
    '{"needs": "sales in 2016", "chart_has": "Sales in million U.S. dollars; 2012-2018", '
    '"match": true, "answer": "8.4", "abstain": false, "evidence": [{"series": "", '
    '"category": "2016", "value": "8.4"}]}\n'
    "Example for the same chart when asked about sales in Europe: "
    '{"needs": "sales in Europe", "chart_has": "Sales in million U.S. dollars; 2012-2018; no '
    'split by region", "match": false, "answer": null, "abstain": true, "evidence": []}\n'
    "Question: "
)

PROMPTS = {
    "prompt/v1": INSTRUCTION_V1,
    "prompt/v2": INSTRUCTION_V2,
    "prompt/v3": INSTRUCTION_V3,
    "prompt/v4": INSTRUCTION_V4,
    "prompt/v5": INSTRUCTION_V5,
}
CHART_PROMPTS = {"prompt/v4"}  # replies start with a "chart" description
CHECK_PROMPTS = {"prompt/v5"}  # replies start with "needs", "chart_has" and "match"
PROMPT_VERSION = "prompt/v3"  # chosen on validation; every config also names its prompt


def user_message(question: str, prompt: str = PROMPT_VERSION) -> dict:
    return {
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[prompt] + question}],
    }


def target_text(ex: Example, chart: str | None = None, check: dict | None = None) -> str:
    """The reply the model is trained to give for an example; with `chart` (prompt/v4), the
    reply starts with that description of the chart; with `check` (prompt/v5), it starts with
    what the question needs, what the chart has, and whether they match (the example's own
    answerability, so the check and the decision always agree)."""
    head: dict = {} if chart is None else {"chart": chart}
    if check is not None:
        head.update(needs=check["needs"], chart_has=check["chart_has"], match=ex.answerable)
    if not ex.answerable:
        reply = {**head, "answer": None, "abstain": True, "evidence": []}
    else:
        reply = {
            **head,
            "answer": ex.answers[0],
            "abstain": False,
            "evidence": [
                {"series": e.series, "category": e.category, "value": e.value} for e in ex.evidence
            ],
        }
    return json.dumps(reply, ensure_ascii=False)


def messages(
    ex: Example,
    with_target: bool,
    prompt: str = PROMPT_VERSION,
    reply: str | None = None,
    chart: str | None = None,
    check: dict | None = None,
) -> list[dict]:
    """The chat for an example; with `with_target`, the reply is `reply` or the training target."""
    msgs = [user_message(ex.question, prompt)]
    if with_target:
        text = target_text(ex, chart, check) if reply is None else reply
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
    return msgs


@dataclass
class Encoded:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    mm_token_type_ids: list[int]  # 1 at image tokens; Qwen3-VL needs it for M-RoPE positions
    pixel_values: object
    image_grid_thw: object
    n_image_tokens: int
    n_supervised: int


DEFAULT_MIN_TOKENS = 64  # the Qwen3-VL processor default (65,536 px)


def image_kwargs(min_tokens: int | None, max_tokens: int | None, token_px: int = 32) -> dict:
    """Processor kwargs that bound the visual tokens per image (one token = token_px² pixels).

    The processor needs both bounds, so a missing minimum falls back to the model default,
    lowered to the maximum when the maximum is smaller.
    """
    if min_tokens is None and max_tokens is None:
        return {}
    if max_tokens is None:
        raise ValueError("a minimum without a maximum is not supported")
    if min_tokens is None:
        min_tokens = min(DEFAULT_MIN_TOKENS, max_tokens)
    if min_tokens > max_tokens:
        raise ValueError(f"min_tokens {min_tokens} exceeds max_tokens {max_tokens}")
    px = token_px * token_px
    return {
        "images_kwargs": {
            "size": {"shortest_edge": min_tokens * px, "longest_edge": max_tokens * px}
        }
    }


def encode(
    processor,
    ex: Example,
    image,
    max_length: int,
    img_kwargs: dict | None = None,
    prompt: str = PROMPT_VERSION,
    mask_unlabeled_evidence: bool = False,
    reply: str | None = None,
    chart: str | None = None,
    check: dict | None = None,
) -> Encoded:
    """Tokenize prompt + target; labels are IGNORE_INDEX everywhere except the reply.

    With `mask_unlabeled_evidence`, an answerable example without an evidence label does not
    supervise its (empty) evidence list: training on "evidence": [] for every unlabeled question
    taught a smoke-test adapter to never cite evidence. Labeled examples and abstentions (whose
    evidence must be empty) are supervised in full.

    `reply` replaces the training target with any reply text (DPO's chosen and rejected replies);
    it is supervised in full. `chart` is the chart description a prompt/v4 target starts with;
    `check` holds the "needs" and "chart_has" texts a prompt/v5 target starts with.
    """
    if reply is None and (prompt in CHART_PROMPTS) != (chart is not None):
        raise ValueError(f"{ex.example_id}: {prompt} targets need a chart description iff v4")
    if reply is None and (prompt in CHECK_PROMPTS) != (check is not None):
        raise ValueError(f"{ex.example_id}: {prompt} targets need a check iff v5")
    img_kwargs = img_kwargs or {}
    full_text = processor.apply_chat_template(
        messages(ex, True, prompt, reply, chart, check), tokenize=False
    )
    prompt_text = processor.apply_chat_template(
        messages(ex, False, prompt), tokenize=False, add_generation_prompt=True
    )
    full = processor(text=[full_text], images=[image], return_tensors="pt", **img_kwargs)
    prompt_enc = processor(text=[prompt_text], images=[image], return_tensors="pt", **img_kwargs)

    ids = full["input_ids"][0].tolist()
    prompt_ids = prompt_enc["input_ids"][0].tolist()
    if ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(f"{ex.example_id}: prompt is not a prefix of the full sequence")
    if len(ids) > max_length:
        raise ValueError(f"{ex.example_id}: {len(ids)} tokens exceeds max_length {max_length}")

    image_token_id = processor.image_token_id
    n_image = sum(t == image_token_id for t in ids)
    expected = int(full["image_grid_thw"][0].prod()) // processor.image_processor.merge_size**2
    if n_image != expected:
        raise ValueError(f"{ex.example_id}: {n_image} image tokens, expected {expected}")

    end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    reply_end = len(ids)
    while reply_end > len(prompt_ids) and ids[reply_end - 1] != end_id:
        reply_end -= 1  # drop what follows the final <|im_end|> (a newline)
    labels = [IGNORE_INDEX] * len(ids)
    labels[len(prompt_ids) : reply_end] = ids[len(prompt_ids) : reply_end]
    if reply_end <= len(prompt_ids) or labels[reply_end - 1] != end_id:
        raise ValueError(f"{ex.example_id}: reply is missing its end-of-turn token")
    if reply is None and mask_unlabeled_evidence and ex.answerable and not ex.evidence:
        _mask_evidence(
            processor.tokenizer,
            ex,
            ids[len(prompt_ids) : reply_end - 1],
            labels,
            len(prompt_ids),
            chart,
            check,
        )

    return Encoded(
        input_ids=ids,
        labels=labels,
        attention_mask=full["attention_mask"][0].tolist(),
        mm_token_type_ids=full["mm_token_type_ids"][0].tolist(),
        pixel_values=full["pixel_values"],
        image_grid_thw=full["image_grid_thw"],
        n_image_tokens=n_image,
        n_supervised=sum(t != IGNORE_INDEX for t in labels),
    )


def _mask_evidence(
    tokenizer,
    ex: Example,
    reply_ids: list[int],
    labels: list[int],
    offset: int,
    chart=None,
    check=None,
):
    """Set labels to IGNORE_INDEX for the tokens that spell the reply's evidence list."""
    target = target_text(ex, chart, check)
    enc = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != reply_ids:
        raise ValueError(f"{ex.example_id}: reply tokens differ from the target's own tokens")
    key = '"evidence": '
    start = target.rindex(key) + len(key)
    end = target.rindex("]") + 1
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a < end and b > start:  # token overlaps the evidence list
            labels[offset + i] = IGNORE_INDEX
