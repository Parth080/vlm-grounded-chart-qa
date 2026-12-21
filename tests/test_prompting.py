import json

import pytest
from PIL import Image

from groundedqa.metrics import score_example
from groundedqa.parse import parse_output
from groundedqa.prompting import (
    IGNORE_INDEX,
    encode,
    image_kwargs,
    messages,
    target_text,
)
from groundedqa.schema import Evidence, Example, Prediction

from conftest import draw_bar_chart

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
SHA = "0" * 64
LOOKUP = (Evidence("", "2019", "42.3"),)


def example(answerable=True, evidence=LOOKUP):
    return Example(
        example_id="e1" if answerable else "e1-p",
        dataset="chartqa",
        dataset_revision="rev",
        source_id="chartqa:a",
        image_path="a.png",
        image_sha256=SHA,
        split="train",
        question="What was the revenue in 2019?" if answerable else "What was it in 2031?",
        answers=("42.3",) if answerable else (),
        answerable=answerable,
        question_source="machine" if answerable else "generated",
        probe_category=None if answerable else "absent_year",
        parent_id=None if answerable else "e1",
        evidence=evidence if answerable else (),
        evidence_method="single_cell_lookup/v1" if answerable and evidence else None,
    )


@pytest.mark.parametrize("answerable", [True, False])
def test_training_targets_parse_and_score_as_correct(answerable):
    ex = example(answerable)
    p = parse_output(target_text(ex))
    pred = Prediction(
        ex.example_id, "t", target_text(ex), p.parse_ok, p.mode, p.answer, p.abstain, p.evidence
    )
    s = score_example(ex, pred)
    assert p.parse_ok and p.mode == "json"
    if answerable:
        assert s.correct_norm and s.correct_reference and s.evidence_correct
    else:
        assert s.abstained and not s.answered


def test_target_without_evidence_label_has_empty_evidence():
    assert json.loads(target_text(example(evidence=())))["evidence"] == []


def test_user_turn_has_exactly_one_image_before_the_text():
    content = messages(example(), with_target=False)[0]["content"]
    assert [c["type"] for c in content] == ["image", "text"]


@pytest.fixture(scope="module")
def processor():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoProcessor.from_pretrained(
            MODEL, revision=REVISION, cache_dir="artifacts/hf_cache", local_files_only=True
        )
    except OSError:
        pytest.skip("Qwen3-VL processor files are not in the local cache")


@pytest.fixture
def chart(tmp_path):
    with Image.open(draw_bar_chart(tmp_path / "c.png", [3, 7, 2], size=(640, 480))) as im:
        return im.convert("RGB")


def test_only_the_reply_is_supervised(processor, chart):
    ex = example()
    enc = encode(processor, ex, chart, max_length=4096)
    supervised = [t for t in enc.labels if t != IGNORE_INDEX]
    assert processor.tokenizer.decode(supervised) == target_text(ex) + "<|im_end|>"
    first = next(i for i, t in enumerate(enc.labels) if t != IGNORE_INDEX)
    assert all(t == IGNORE_INDEX for t in enc.labels[:first])  # the whole prompt is masked
    assert enc.labels[first:] == enc.input_ids[first : len(enc.labels) - 1] + [IGNORE_INDEX]


def test_image_tokens_match_the_image_grid(processor, chart):
    enc = encode(processor, example(), chart, max_length=4096)
    grid = enc.image_grid_thw[0].tolist()
    assert enc.n_image_tokens == grid[0] * grid[1] * grid[2] // 4
    assert enc.input_ids.count(processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")) == 1


def test_token_cap_bounds_the_image(processor, chart):
    full = encode(processor, example(), chart, max_length=4096)
    capped = encode(processor, example(), chart, 4096, image_kwargs(None, 64))
    assert capped.n_image_tokens <= 64 < full.n_image_tokens


def test_overlong_sequences_are_rejected_not_truncated(processor, chart):
    with pytest.raises(ValueError, match="exceeds max_length"):
        encode(processor, example(), chart, max_length=100)


def test_abstention_target_is_supervised(processor, chart):
    ex = example(answerable=False)
    enc = encode(processor, ex, chart, max_length=4096)
    supervised = [t for t in enc.labels if t != IGNORE_INDEX]
    assert json.loads(processor.tokenizer.decode(supervised).removesuffix("<|im_end|>")) == {
        "answer": None,
        "abstain": True,
        "evidence": [],
    }


def test_image_token_types_mark_exactly_the_image_tokens(processor, chart):
    enc = encode(processor, example(), chart, max_length=4096)
    marked = [i for i, v in enumerate(enc.mm_token_type_ids) if v == 1]
    pads = [i for i, t in enumerate(enc.input_ids) if t == processor.image_token_id]
    assert marked == pads and len(enc.mm_token_type_ids) == len(enc.input_ids)


def test_prompt_v2_has_no_placeholder_to_copy():
    from groundedqa.prompting import PROMPTS

    for v in ("prompt/v2", "prompt/v3"):
        assert "<" not in PROMPTS[v] and ">" not in PROMPTS[v]
    assert "<answer>" in PROMPTS["prompt/v1"]  # kept unchanged to reproduce earlier runs


@pytest.mark.parametrize("prompt", ["prompt/v1", "prompt/v2", "prompt/v3"])
def test_both_prompts_supervise_only_the_reply(processor, chart, prompt):
    ex = example()
    enc = encode(processor, ex, chart, max_length=4096, prompt=prompt)
    supervised = [t for t in enc.labels if t != IGNORE_INDEX]
    assert processor.tokenizer.decode(supervised) == target_text(ex) + "<|im_end|>"


def _supervised_text(processor, enc):
    return processor.tokenizer.decode([t for t in enc.labels if t != IGNORE_INDEX])


def test_unlabeled_answer_does_not_supervise_its_empty_evidence(processor, chart):
    ex = example(evidence=())
    masked = encode(processor, ex, chart, 4096, prompt="prompt/v3", mask_unlabeled_evidence=True)
    full = encode(processor, ex, chart, 4096, prompt="prompt/v3")
    text = _supervised_text(processor, masked)
    assert "[]" not in text and '"answer": "42.3"' in text and text.endswith("<|im_end|>")
    assert 0 < full.n_supervised - masked.n_supervised <= 3  # only the evidence tokens
    assert masked.input_ids == full.input_ids  # the model still sees the whole reply


@pytest.mark.parametrize("answerable", [True, False])
def test_labeled_answers_and_abstentions_stay_fully_supervised(processor, chart, answerable):
    ex = example(answerable=answerable)  # the answerable default carries an evidence label
    masked = encode(processor, ex, chart, 4096, prompt="prompt/v3", mask_unlabeled_evidence=True)
    assert _supervised_text(processor, masked) == target_text(ex) + "<|im_end|>"


SUMMARY = "Revenue in million U.S. dollars; 2015-2020"


@pytest.mark.parametrize("answerable", [True, False])
def test_v4_reply_starts_with_the_chart_and_is_supervised(processor, chart, answerable):
    ex = example(answerable=answerable)
    enc = encode(processor, ex, chart, 4096, prompt="prompt/v4", chart=SUMMARY)
    text = _supervised_text(processor, enc)
    assert text == target_text(ex, SUMMARY) + "<|im_end|>"
    assert text.startswith('{"chart": "Revenue in million U.S. dollars; 2015-2020", "answer": ')
    p = parse_output(target_text(ex, SUMMARY))
    assert p.parse_ok and p.abstain is (not answerable)


def test_v4_masks_unlabeled_evidence_but_keeps_the_chart(processor, chart):
    ex = example(evidence=())
    masked = encode(
        processor, ex, chart, 4096, prompt="prompt/v4", mask_unlabeled_evidence=True, chart=SUMMARY
    )
    text = _supervised_text(processor, masked)
    assert SUMMARY in text and "[]" not in text and '"answer": "42.3"' in text


def test_v4_needs_a_chart_and_v3_refuses_one(processor, chart):
    with pytest.raises(ValueError):
        encode(processor, example(), chart, 4096, prompt="prompt/v4")
    with pytest.raises(ValueError):
        encode(processor, example(), chart, 4096, prompt="prompt/v3", chart=SUMMARY)


CHECK = {"needs": "revenue in 2019", "chart_has": "Revenue in million U.S. dollars; 2015-2020"}


@pytest.mark.parametrize("answerable", [True, False])
def test_v5_reply_starts_with_the_check_and_match_follows_answerability(
    processor, chart, answerable
):
    ex = example(answerable=answerable)
    enc = encode(processor, ex, chart, 4096, prompt="prompt/v5", check=CHECK)
    text = _supervised_text(processor, enc)
    assert text == target_text(ex, check=CHECK) + "<|im_end|>"
    reply = json.loads(target_text(ex, check=CHECK))
    assert list(reply)[:3] == ["needs", "chart_has", "match"]
    assert reply["match"] is answerable and reply["abstain"] is (not answerable)
    p = parse_output(target_text(ex, check=CHECK))
    assert p.parse_ok and p.abstain is (not answerable)


def test_v5_masks_unlabeled_evidence_but_keeps_the_check(processor, chart):
    ex = example(evidence=())
    masked = encode(
        processor, ex, chart, 4096, prompt="prompt/v5", mask_unlabeled_evidence=True, check=CHECK
    )
    text = _supervised_text(processor, masked)
    assert CHECK["chart_has"] in text and '"match": true' in text and "[]" not in text


def test_v5_needs_a_check_and_v3_refuses_one(processor, chart):
    with pytest.raises(ValueError):
        encode(processor, example(), chart, 4096, prompt="prompt/v5")
    with pytest.raises(ValueError):
        encode(processor, example(), chart, 4096, prompt="prompt/v3", check=CHECK)
