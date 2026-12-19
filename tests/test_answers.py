import pytest

from groundedqa.answers import best_match, chartqa_relaxed, parse_number, relaxed_norm


@pytest.mark.parametrize(
    "pred, target, expected",
    [
        ("42", "42", True),
        ("43", "42", True),  # 2.4% off: within 5%
        ("45", "42", False),  # 7.1% off
        ("Italy", "italy", True),
        (" Italy ", "Italy", True),  # surrounding whitespace is stripped
        ("45%", "45", False),  # reference quirk: 45% is read as 0.45
        ("1,000", "1000", False),  # reference quirk: commas are not numeric
        ("0", "0", True),  # zero target falls back to string match...
        ("0.0", "0", False),  # ...so an equal number written differently fails
        ("2020", "2019", True),  # years get the 5% tolerance
    ],
)
def test_chartqa_relaxed_reference_behavior(pred, target, expected):
    assert chartqa_relaxed(pred, target) is expected


@pytest.mark.parametrize(
    "pred, target, expected",
    [
        ("45%", "45", True),
        ("1,000", "1000", True),
        ("$5.2", "5.2", True),
        ("-$3", "-3", True),
        ("0.0", "0", True),
        ("0.01", "0", False),  # zero needs an exact zero
        ("Italy.", "italy", True),
        ("United  Kingdom", "united kingdom", True),
        ("Yes", "yes", True),
        ("no", "yes", False),
        ("[Niger, Gambia]", "[Gambia, Niger]", True),  # any order
        ("[Gambia]", "[Gambia, Niger]", False),
        ("[italy, 22.5]", "[Italy , 22]", True),  # items compared with the same rules
        ("Gambia, Niger", "[Gambia, Niger]", False),  # a list target needs a list answer
        ("about 42", "42", False),  # no free-text number extraction
        ("2020", "2019", False),  # years must match exactly
        ("2019.0", "2019", True),
        ("2000", "2100.5", True),  # not a year target: ordinary 5% rule
    ],
)
def test_relaxed_norm(pred, target, expected):
    assert relaxed_norm(pred, target) is expected


@pytest.mark.parametrize(
    "text, value",
    [
        ("1,234", 1234.0),
        ("45%", 45.0),
        ("$5", 5.0),
        ("-3.5", -3.5),
        (".5", 0.5),
        ("abc", None),
        ("12 million", None),
        ("", None),
    ],
)
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_best_match_accepts_any_target():
    assert best_match("2019", ("2018", "2019"))
    assert not best_match("2020", ("2018", "2019"))
    assert best_match("2020", ("2018", "2019"), metric=chartqa_relaxed)  # the reference quirk
