"""Checks on the written-twin pipeline: table lookups and the probe "needs" rewrite."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from assemble_written import cell, extreme_ok  # noqa: E402
from build_v4_mix import swapped_terms  # noqa: E402

TWO_COL = [["Characteristic", "Revenue"], ["2019", "42.3"], ["2020", "51.0"]]
MULTI = [["Characteristic", "Male", "Female"], ["2015", "3653", "3041"], ["2016", "3675", "3075"]]


def test_cell_reads_a_single_column_table_with_an_empty_series():
    assert cell(TWO_COL, "", "2019") == ("", "2019", "42.3")
    assert cell(TWO_COL, "Revenue", "2019") == ("", "2019", "42.3")
    assert cell(TWO_COL, "Male", "2019") is None  # no such series
    assert cell(TWO_COL, "", "2031") is None  # no such category


def test_cell_requires_the_named_series_on_a_multi_series_table():
    assert cell(MULTI, "Female", "2015") == ("Female", "2015", "3041")
    assert cell(MULTI, "", "2015") is None  # the series must be named


def test_extreme_ok_accepts_only_the_unique_maximum_or_minimum():
    assert extreme_ok(MULTI, ("Female", "2016", "3075"), "label_max")
    assert not extreme_ok(MULTI, ("Female", "2015", "3041"), "label_max")
    assert extreme_ok(MULTI, ("Male", "2015", "3653"), "label_min")
    tied = [["Characteristic", "A"], ["x", "1"], ["y", "1"]]
    assert not extreme_ok(tied, ("", "x", "1"), "label_max")


@pytest.mark.parametrize(
    ("parent", "probe", "expected"),
    [
        (
            "What was the income in 2019?",
            "What was the income in February 2019?",
            ("2019", "February 2019"),
        ),
        ("What is the value of Malta?", "What is the value of Belarus?", ("Malta", "Belarus")),
        (
            "What's the sales share of Men in 2020?",
            "What's the operating income share of Men in 2020?",
            ("sales", "operating income"),
        ),
    ],
)
def test_swapped_terms_finds_the_one_changed_span(parent, probe, expected):
    assert swapped_terms(parent, probe) == expected


def test_swapped_terms_returns_none_when_nothing_was_added():
    assert swapped_terms("Same question?", "Same question?") is None
