import json

import pytest

from groundedqa.data.checks import chart_has, load_checks, validate


def test_chart_has_appends_a_clause_only_when_given():
    assert chart_has("Sales; 2010-2020") == "Sales; 2010-2020"
    assert (
        chart_has("Sales; 2010-2020", "no split by region.")
        == "Sales; 2010-2020; no split by region"
    )


def test_validate_rejects_empty_long_or_quoted_text():
    assert validate({"needs": "sales in 2016", "chart_has": "Sales; 2010-2020"}) == []
    assert validate({"needs": "", "chart_has": "x"})
    assert validate({"needs": "x" * 200, "chart_has": "x"})
    assert validate({"needs": 'the "best" year', "chart_has": "x"})


def test_load_checks_refuses_duplicates(tmp_path):
    row = {"example_id": "a", "needs": "sales", "chart_has": "Sales; 2010-2020"}
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(row) + "\n")
    assert load_checks(p) == {"a": {"needs": "sales", "chart_has": "Sales; 2010-2020"}}
    p.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        load_checks(p)


def test_parse_keeps_the_v5_match_flag_and_ignores_it_otherwise():
    from groundedqa.parse import parse_output

    v5 = parse_output(
        '{"needs": "sales in Europe", "chart_has": "Sales; 2012-2018", "match": false, '
        '"answer": null, "abstain": true, "evidence": []}'
    )
    assert v5.parse_ok and v5.abstain and v5.match is False
    v3 = parse_output('{"answer": "8.4", "abstain": false, "evidence": []}')
    assert v3.parse_ok and v3.match is None


def test_check_obeyed_marks_a_reply_that_contradicts_its_own_check():
    from groundedqa.metrics import score_example, summarize
    from groundedqa.schema import Example, Prediction

    def ex(eid, answerable):
        return Example(
            example_id=eid, dataset="d", dataset_revision="r", source_id="c",
            image_path="a.png", image_sha256="0" * 64, split="val",
            question="q?", answers=("1",) if answerable else (),
            answerable=answerable, question_source="human",
            probe_category=None if answerable else "written_breakdown",
            parent_id=None if answerable else "x",
        )  # fmt: skip

    def pred(eid, abstain, match):
        return Prediction(eid, "run", "{}", True, "json", None if abstain else "1", abstain,
                          match=match)  # fmt: skip

    obeyed = score_example(ex("a", False), pred("a", True, False))
    broken = score_example(ex("b", False), pred("b", False, False))  # said no match, answered
    silent = score_example(ex("c", True), pred("c", False, None))
    assert obeyed.check_obeyed and obeyed.check_stated
    assert broken.check_obeyed is False
    assert silent.check_obeyed is None and not silent.check_stated
    rows = {(r["metric"]): r for r in summarize([obeyed, broken, silent])}
    assert rows["check_stated_rate"]["numerator"] == 2
    assert rows["check_obeyed_rate"] == {
        "metric": "check_obeyed_rate", "version": "metrics/v2",
        "numerator": 1, "denominator": 2, "value": 0.5,
    }  # fmt: skip
