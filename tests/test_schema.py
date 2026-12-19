import pytest

from groundedqa.schema import Evidence, Example, Prediction, read_examples, write_jsonl

SHA = "0" * 64


def make(**overrides) -> Example:
    base = dict(
        example_id="x-1",
        dataset="chartqa",
        dataset_revision="rev",
        source_id="chartqa:a",
        image_path="train/png/a.png",
        image_sha256=SHA,
        split="train",
        question="What is the value in 2019?",
        answers=("42.3",),
        answerable=True,
        question_source="human",
    )
    base.update(overrides)
    return Example(**base)


def test_example_roundtrip(tmp_path):
    ex = make(evidence=(Evidence("Revenue", "2019", "42.3"),), evidence_method="table_lookup")
    path = tmp_path / "ex.jsonl"
    assert write_jsonl(path, [ex]) == 1
    assert list(read_examples(path)) == [ex]


def test_probe_roundtrip_keeps_parent():
    probe = make(
        example_id="x-1-p",
        answers=(),
        answerable=False,
        question_source="generated",
        probe_category="absent_series",
        parent_id="x-1",
    )
    assert Example.from_dict(probe.to_dict()) == probe


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(split="dev"), "split"),
        (dict(question="  "), "question is empty"),
        (dict(answers=()), "no accepted answers"),
        (dict(answerable=False), "must not list answers"),
        (
            dict(
                answerable=False,
                answers=(),
                evidence=(Evidence("s", "c", "1"),),
                evidence_method="m",
            ),
            "empty evidence",
        ),
        (dict(evidence=(Evidence("s", "c", "1"),)), "evidence_method"),
        (dict(probe_category="absent_series"), "parent_id"),
        (dict(image_sha256="abc"), "64-character"),
        (dict(question_source="crowd"), "question_source"),
    ],
)
def test_invalid_examples_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        make(**overrides)


def test_unknown_fields_are_rejected():
    d = make().to_dict()
    d["extra"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        Example.from_dict(d)


def test_prediction_roundtrip_keeps_null_confidence():
    p = Prediction(
        example_id="x-1", run_id="r1", raw_text="{}", parse_ok=True, answer=None, abstain=True
    )
    again = Prediction.from_dict(p.to_dict())
    assert again == p and again.confidence is None and again.evidence == []
