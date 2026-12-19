import pytest

from groundedqa.parse import parse_output
from groundedqa.schema import Evidence


def test_parses_answer_with_evidence():
    p = parse_output(
        '{"answer": "42.3", "abstain": false, '
        '"evidence": [{"series": "Revenue", "category": "2019", "value": 42.3}]}'
    )
    assert p.parse_ok and p.mode == "json"
    assert p.answer == "42.3" and not p.abstain
    assert p.evidence == [Evidence("Revenue", "2019", "42.3")]


def test_parses_abstention():
    p = parse_output('{"answer": null, "abstain": true, "evidence": []}')
    assert p.parse_ok and p.abstain and p.answer is None and p.evidence == []


@pytest.mark.parametrize(
    "raw",
    [
        '```json\n{"answer": "7", "abstain": false, "evidence": []}\n```',
        '<think>reading the bars</think>{"answer": "7", "abstain": false, "evidence": []}',
        'Here you go: {"answer": 7, "abstain": false} Hope that helps.',
        '{"answer": "7", "abstain": false, "evidence": [{"category": "A", "value": 7}]}',
    ],
)
def test_tolerates_wrappers_and_optional_fields(raw):
    p = parse_output(raw)
    assert p.parse_ok and p.answer == "7" and not p.abstain


def test_integer_valued_floats_lose_the_trailing_zero():
    assert parse_output('{"answer": 2019.0, "abstain": false}').answer == "2019"


def test_braces_inside_strings_do_not_break_extraction():
    p = parse_output('{"answer": "a {b} c", "abstain": false, "evidence": []}')
    assert p.parse_ok and p.answer == "a {b} c"


@pytest.mark.parametrize(
    "raw, error",
    [
        ('{"answer": "7", "abstain": "no"}', "must be true or false"),
        ('{"answer": "7"}', "must be true or false"),
        ('{"answer": "7", "abstain": true, "evidence": []}', "abstain is true"),
        (
            '{"answer": null, "abstain": true, "evidence": [{"category": "x", "value": 1}]}',
            "abstain is true",
        ),
        ('{"answer": "", "abstain": false}', "answer is empty"),
        ('{"answer": "7", "abstain": false, "evidence": {"category": "x"}}', "must be a list"),
        ('{"answer": "7", "abstain": false, "evidence": [{"value": 1}]}', "need 'category'"),
        ('{"answer": {"a": 1}, "abstain": false}', "string or number"),
        ('{"answer": [["7"]], "abstain": false}', "string or number"),
        ('{"answer": "7", "abstain": false', "unclosed JSON"),
        ('{"answer": "7", "abstain": fals}', "invalid JSON"),
        ("   ", "empty output"),
    ],
)
def test_rejects_malformed_or_inconsistent_json(raw, error):
    p = parse_output(raw)
    assert not p.parse_ok
    assert error in p.error


def test_plain_text_falls_back_and_is_marked():
    p = parse_output("42.3\n(read from the 2019 bar)")
    assert p.parse_ok and p.mode == "text_fallback" and p.answer == "42.3" and p.evidence == []


@pytest.mark.parametrize(
    "raw",
    [
        "The chart does not show data for 2031.",
        "This information is not shown in the chart.",
        "Cannot be determined from the chart.",
        "Unanswerable",
    ],
)
def test_plain_text_refusals_count_as_abstentions(raw):
    p = parse_output(raw)
    assert p.parse_ok and p.mode == "text_fallback" and p.abstain and p.answer is None


def test_broken_json_is_not_reread_as_text():
    # A malformed object must not become a "plain answer" that could be scored as correct.
    p = parse_output('{"answer": "42", "abstain": fals}')
    assert not p.parse_ok and p.mode == "json"


def test_cut_off_reply_is_reported_as_truncated_not_parsed_from_inside():
    # A reply cut off mid-evidence still contains a complete inner object; it must not be used.
    raw = (
        '{"answer": "10", "abstain": false, "evidence": '
        '[{"series": "A", "category": "x", "value": "1"}, {"series":'
    )
    p = parse_output(raw)
    assert not p.parse_ok and "unclosed" in p.error


@pytest.mark.parametrize("word", ["null", "None", "n/a"])
def test_null_word_answer_with_abstain_is_an_abstention(word):
    p = parse_output(f'{{"answer": "{word}", "abstain": true, "evidence": []}}')
    assert p.parse_ok and p.abstain and p.answer is None


def test_null_word_is_a_real_answer_when_not_abstaining():
    p = parse_output('{"answer": "None", "abstain": false, "evidence": []}')
    assert p.parse_ok and p.answer == "None"


def test_brace_inside_a_value_leaves_the_object_unclosed():
    raw = (
        '{"answer": "4400", "abstain": false, "evidence": [{"category": "2020", "value": "4400}"]}'
    )
    p = parse_output(raw)
    assert not p.parse_ok and "unclosed" in p.error


def test_list_answer_uses_chartqa_list_form_and_scores():
    from groundedqa.answers import relaxed_norm

    p = parse_output('{"answer": ["Gambia", "Niger"], "abstain": false, "evidence": []}')
    assert p.parse_ok and p.answer == "[Gambia, Niger]"
    assert relaxed_norm(p.answer, "[Niger, Gambia]")
