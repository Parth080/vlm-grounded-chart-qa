import pytest

from groundedqa.data.evidence import chart_family, single_cell_evidence
from groundedqa.schema import Evidence

ONE_SERIES = (["Year", "Revenue in million USD"], [["2018", "40.1"], ["2019", "42.3"]])
TWO_SERIES = (["Year", "Dog owners", "Cat owners"], [["Food", "442", "329"], ["Toys", "48", "13"]])


@pytest.mark.parametrize(
    "source_id, family",
    [
        ("chartqa:10095", "pew"),
        ("chartqa:two_col_2811", "statista"),
        ("chartqa:multi_col_60926", "statista"),
        ("chartqa:OECD_HEALTH_001", "oecd"),
        ("chartqa:00006834003065", "owid"),
        ("chartqa:mystery", "unknown"),
    ],
)
def test_chart_family(source_id, family):
    assert chart_family(source_id) == family


def test_single_series_lookup_has_empty_series():
    ev = single_cell_evidence("What was the revenue in 2019?", "42.3", *ONE_SERIES, "statista")
    assert ev == (Evidence("", "2019", "42.3"),)


def test_multi_series_lookup_needs_the_series_named():
    ev = single_cell_evidence(
        "How much do dog owners spend on food?", "442", *TWO_SERIES, "statista"
    )
    assert ev == (Evidence("Dog owners", "Food", "442"),)
    assert (
        single_cell_evidence("How much is spent on food?", "442", *TWO_SERIES, "statista") is None
    )


@pytest.mark.parametrize(
    "question, answer, family",
    [
        ("What was the revenue in 2019?", "42.3", "pew"),  # untrusted table
        ("What was the revenue in 2019?", "Revenue", "statista"),  # text answer
        ("What was the revenue in 2020?", "42.3", "statista"),  # row not named
        ("What is the sum of both years?", "82.4", "statista"),  # not a single cell
        ("What was the revenue in 2019?", "42", "statista"),  # no exact cell match
    ],
)
def test_rule_does_not_apply(question, answer, family):
    assert single_cell_evidence(question, answer, *ONE_SERIES, family) is None


def test_ambiguous_value_is_not_labeled():
    header, rows = ["Year", "Value"], [["2018", "5"], ["2019", "5"]]
    assert single_cell_evidence("Value in 2019?", "5", header, rows, "statista") is None


def test_row_label_must_match_whole_words():
    header, rows = ["Country", "Share"], [["Niger", "12"], ["Nigeria", "30"]]
    assert single_cell_evidence("What is Nigeria's share?", "12", header, rows, "statista") is None
    assert single_cell_evidence("What is Nigeria's share?", "30", header, rows, "statista") == (
        Evidence("", "Nigeria", "30"),
    )
