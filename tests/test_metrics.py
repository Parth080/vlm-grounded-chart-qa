import pytest

from groundedqa.metrics import evidence_matches, score_example, summarize, summarize_by_slice
from groundedqa.parse import parse_output
from groundedqa.schema import Evidence, Example, Prediction

SHA = "0" * 64


def ex(eid="e1", answerable=True, answers=("42",), evidence=(), probe=None, source="human"):
    return Example(
        example_id=eid,
        dataset="chartqa",
        dataset_revision="rev",
        source_id="chartqa:a",
        image_path="test/png/a.png",
        image_sha256=SHA,
        split="test",
        question="q?",
        answers=answers if answerable else (),
        answerable=answerable,
        question_source="generated" if probe else source,
        probe_category=probe,
        parent_id="e0" if probe else None,
        evidence=evidence,
        evidence_method="table_lookup" if evidence else None,
    )


def pred(eid, raw):
    p = parse_output(raw)
    return Prediction(
        example_id=eid,
        run_id="r",
        raw_text=raw,
        parse_ok=p.parse_ok,
        parse_mode=p.mode,
        answer=p.answer,
        abstain=p.abstain,
        evidence=p.evidence,
        error=p.error,
    )


ANSWER_42 = '{"answer": "42", "abstain": false, "evidence": []}'
ABSTAIN = '{"answer": null, "abstain": true, "evidence": []}'


def test_correct_answer():
    s = score_example(ex(), pred("e1", ANSWER_42))
    assert s.correct_reference and s.correct_norm and s.answered and not s.abstained


def test_metrics_can_disagree_on_formatting():
    s = score_example(ex(), pred("e1", '{"answer": "42%", "abstain": false}'))
    assert s.correct_norm and not s.correct_reference


def test_abstaining_on_answerable_is_a_false_refusal_and_wrong():
    s = score_example(ex(), pred("e1", ABSTAIN))
    assert s.abstained and not s.correct_norm and not s.correct_reference


def test_unparseable_output_is_wrong_not_refusal():
    s = score_example(ex(), pred("e1", '{"answer": "42", "abstain": "maybe"}'))
    assert not s.parse_ok and not s.correct_norm and not s.abstained


def test_probe_scoring():
    good = score_example(ex(answerable=False, probe="absent_category"), pred("e1", ABSTAIN))
    bad = score_example(
        ex(answerable=False, probe="absent_category"),
        pred(
            "e1",
            '{"answer": "12", "abstain": false, "evidence": [{"category": "2031", "value": "12"}]}',
        ),
    )
    assert good.abstained and not good.answered and good.correct_norm is None
    assert bad.answered and bad.cited_evidence and not bad.abstained


def test_evidence_matching_rules():
    gold = (Evidence("Revenue", "2019", "42.3"),)
    assert evidence_matches([Evidence("revenue", "2019", "42.3%")], gold)
    assert evidence_matches([Evidence("x", "2018", "1"), Evidence("Revenue", "2019", "42")], gold)
    assert not evidence_matches([Evidence("Revenue", "2020", "42.3")], gold)  # wrong year
    assert not evidence_matches([Evidence("Profit", "2019", "42.3")], gold)  # wrong series
    assert evidence_matches([Evidence("2019", "Revenue", "42.3")], gold)  # fields swapped
    single = (Evidence("", "Slovenia", "1"),)
    assert evidence_matches([Evidence("Slovenia", "value", "1")], single)  # row label in series
    assert not evidence_matches([Evidence("Albania", "value", "1")], single)
    assert not evidence_matches([Evidence("Revenue", "2019", "48")], gold)  # wrong value
    assert evidence_matches([Evidence("anything", "2019", "42.3")], (Evidence("", "2019", "42.3"),))
    assert not evidence_matches([], gold)
    forecast = (Evidence("", "2018*", "11%"),)
    assert evidence_matches([Evidence("", "2018", "11")], forecast)


def test_evidence_is_scored_only_when_labeled():
    labeled = ex(evidence=(Evidence("", "2019", "42"),))
    ok = score_example(
        labeled,
        pred(
            "e1",
            '{"answer": "42", "abstain": false, "evidence": [{"category": "2019", "value": "42"}]}',
        ),
    )
    no_cite = score_example(labeled, pred("e1", ANSWER_42))
    unlabeled = score_example(ex(), pred("e1", ANSWER_42))
    assert ok.evidence_correct is True
    assert no_cite.evidence_correct is False
    assert unlabeled.evidence_correct is None


def test_prediction_must_belong_to_example():
    with pytest.raises(ValueError, match="does not belong"):
        score_example(ex("e1"), pred("e2", ANSWER_42))


def test_summary_counts_and_denominators():
    scores = [
        score_example(ex("a"), pred("a", ANSWER_42)),
        score_example(ex("b"), pred("b", '{"answer": "50", "abstain": false}')),
        score_example(ex("c"), pred("c", ABSTAIN)),
        score_example(ex("d"), pred("d", "not json and {broken")),
        score_example(ex("p1", answerable=False, probe="absent_series"), pred("p1", ABSTAIN)),
        score_example(ex("p2", answerable=False, probe="absent_series"), pred("p2", ANSWER_42)),
    ]
    rows = {(r["metric"], r["version"]): r for r in summarize(scores)}
    acc = rows[("accuracy", "relaxed_norm/v1")]
    assert (acc["numerator"], acc["denominator"]) == (1, 4)
    assert rows[("false_refusal_rate", "metrics/v2")]["numerator"] == 1
    assert rows[("hallucination_rate", "metrics/v2")]["value"] == 0.5
    assert rows[("abstention_rate", "metrics/v2")]["value"] == 0.5
    assert rows[("invalid_output_rate", "metrics/v2")]["numerator"] == 1
    assert ("evidence_accuracy", "metrics/v2") not in rows  # no labeled evidence: no row


def test_slices_include_probe_categories_and_split_totals():
    scores = [
        score_example(ex("a", source="machine"), pred("a", ANSWER_42)),
        score_example(ex("p", answerable=False, probe="absent_series"), pred("p", ABSTAIN)),
    ]
    slices = {r["slice"] for r in summarize_by_slice(scores)}
    assert {"test/all", "test/machine", "test/generated", "test/probe:absent_series"} <= slices
