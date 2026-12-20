import pytest

from groundedqa.data.probes import (
    chart_words,
    make_currency_probe,
    make_granularity_probe,
    make_metric_probe,
    make_probe,
)
from groundedqa.schema import Evidence, Example

SHA = "0" * 64


def parent(question, category, eid="chartqa-test-m-00001", series=""):
    return Example(
        example_id=eid,
        dataset="chartqa",
        dataset_revision="rev",
        source_id="chartqa:two_col_1",
        image_path="test/png/two_col_1.png",
        image_sha256=SHA,
        split="test",
        question=question,
        answers=("42",),
        answerable=True,
        question_source="machine",
        evidence=(Evidence(series, category, "42"),),
        evidence_method="single_cell_lookup/v1",
    )


YEARS = chart_words(
    ["Year", "Revenue"],
    [["2015", "30"], ["2016", "35"], ["2017", "42"]],
    {"general_figure_info": {"title": {"text": "Revenue 2015 to 2017"}}},
)
COUNTRIES = chart_words(
    ["Country", "Share"], [["Slovenia", "1"], ["Albania", "0.96"], ["Brazil", "0.7"]], None
)


def test_year_probe_uses_a_year_well_outside_the_chart():
    p = make_probe(parent("What was the revenue in 2017?", "2017"), YEARS)
    assert p is not None and p.probe_category == "absent_year"
    year = int(p.question.rsplit(" ", 1)[1].rstrip("?"))
    assert year >= 2017 + 3 or year <= 2015 - 3
    assert p.question == f"What was the revenue in {year}?"


def test_probe_is_an_unanswerable_child_of_its_parent():
    par = parent("What was the revenue in 2017?", "2017")
    p = make_probe(par, YEARS)
    assert not p.answerable and p.answers == () and p.evidence == ()
    assert p.parent_id == par.example_id and p.example_id == par.example_id + "-p"
    assert p.split == par.split and p.image_sha256 == par.image_sha256
    assert p.question_source == "generated"


def test_country_probe_avoids_every_country_on_the_chart():
    for i in range(40):
        p = make_probe(parent("What is the value of Slovenia?", "Slovenia", eid=f"e{i}"), COUNTRIES)
        new = p.question.removeprefix("What is the value of ").rstrip("?")
        assert p.probe_category == "absent_country"
        assert new.lower() not in {"slovenia", "albania", "brazil"}


def test_probes_are_deterministic():
    par = parent("What is the value of Slovenia?", "Slovenia")
    assert make_probe(par, COUNTRIES) == make_probe(par, COUNTRIES)


def test_forecast_marker_and_case_are_handled():
    p = make_probe(parent("what was the revenue in 2017?", "2017*"), YEARS)
    assert p is not None and "2017" not in p.question


def test_no_probe_when_rule_does_not_apply():
    assert make_probe(parent("What is the share of Cattle?", "Cattle"), COUNTRIES) is None
    # The category text must appear in the question to be swapped.
    assert make_probe(parent("What is the latest value?", "2017"), YEARS) is None


def test_whole_word_swap_does_not_touch_substrings():
    words = chart_words(["Country", "Share"], [["Niger", "12"], ["Nigeria", "30"]], None)
    p = make_probe(parent("Compare Niger to Nigeria for Niger", "Niger"), words)
    assert p.question.count("Nigeria") == 1 and "Niger " not in p.question + " "


def test_granularity_probe_asks_for_a_sub_year_period_on_a_yearly_chart():
    p = make_granularity_probe(
        parent("What was the revenue in 2017?", "2017"), YEARS, ["2015", "2016", "2017*"]
    )
    assert p is not None and p.probe_category == "absent_granularity"
    assert (
        p.example_id.endswith("-pg")
        and "2017" in p.question
        and p.question != "What was the revenue in 2017?"
    )
    assert not p.answerable and p.evidence == ()


def test_no_granularity_probe_unless_every_row_is_a_year_and_no_sub_year_text():
    par = parent("What was the revenue in 2017?", "2017")
    assert make_granularity_probe(par, YEARS, ["2016", "Total"]) is None
    quarterly = chart_words(["Quarter", "Revenue"], [["Q1 2017", "3"]], None)
    assert make_granularity_probe(par, quarterly, ["2016", "2017"]) is None


def test_metric_probe_swaps_the_measure_within_its_family():
    words = chart_words(["Year", "Revenue in million USD"], [["2019", "42.3"]], None)
    p = make_metric_probe(parent("What was the revenue of Acme in 2019?", "2019"), words)
    assert p is not None and p.probe_category == "absent_metric" and p.example_id.endswith("-pm")
    swapped = p.question.removeprefix("What was the ").removesuffix(" of Acme in 2019?")
    assert swapped in {"net income", "operating income", "profit", "EBITDA"}


def test_metric_probe_avoids_measures_shown_on_the_chart():
    words = chart_words(
        ["Year", "Revenue", "Net income", "Operating income", "Profit"],
        [["2019", "1", "2", "3", "4"]],
        None,
    )
    p = make_metric_probe(parent("What was the revenue in 2019?", "2019"), words)
    assert p.question == "What was the EBITDA in 2019?"


def test_metric_probe_needs_the_asked_measure_on_the_chart():
    words = chart_words(["Year", "Number of users"], [["2019", "5"]], None)
    assert make_metric_probe(parent("What was the revenue in 2019?", "2019"), words) is None


def test_metric_swap_keeps_sentence_case_mid_sentence():
    words = chart_words(["Year", "Exports in billion USD"], [["2019", "5"]], None)
    p = make_metric_probe(parent("What were Kuwait's exports in 2019?", "2019"), words)
    assert p.question == "What were Kuwait's imports in 2019?"


@pytest.mark.parametrize(
    "question",
    ["What was the net revenue of Acme in 2019?", "What was the sales value of Acme in 2019?"],
)
def test_metric_probe_skips_qualified_or_compound_measures(question):
    words = chart_words(["Year", "Revenue and sales value"], [["2019", "5"]], None)
    assert make_metric_probe(parent(question, "2019"), words) is None


def test_granularity_probe_skips_a_year_used_as_part_of_a_name():
    q = "How much were the player expenses in the 2017 season?"
    assert make_granularity_probe(parent(q, "2017"), YEARS, ["2016", "2017"]) is None


USD_CHART = chart_words(["Year", "Revenue in million U.S. dollars"], [["2019", "5"]], None)


@pytest.mark.parametrize("phrase", ["U.S. dollars", "US dollars", "dollars"])
def test_currency_probe_swaps_to_a_currency_the_chart_does_not_show(phrase):
    p = make_currency_probe(parent(f"What was the revenue in {phrase} in 2019?", "2019"), USD_CHART)
    assert p is not None and p.probe_category == "absent_currency" and p.example_id.endswith("-pc")
    assert p.question.removeprefix("What was the revenue in ").removesuffix(" in 2019?") in {
        "euros",
        "British pounds",
        "Japanese yen",
    }


def test_currency_probe_needs_the_named_currency_on_the_chart():
    euro_chart = chart_words(["Year", "Revenue in million euros"], [["2019", "5"]], None)
    assert (
        make_currency_probe(parent("What was the revenue in dollars in 2019?", "2019"), euro_chart)
        is None
    )
    assert make_currency_probe(parent("What was the revenue in 2019?", "2019"), USD_CHART) is None


def test_currency_probe_replaces_the_whole_currency_name():
    yen_chart = chart_words(["Year", "Expenses in billion Japanese yen"], [["2013", "5"]], None)
    q = "How many Japanese yen did Kawasaki spend in 2013?"
    p = make_currency_probe(parent(q, "2013"), yen_chart)
    assert p.question in {
        "How many U.S. dollars did Kawasaki spend in 2013?",
        "How many euros did Kawasaki spend in 2013?",
    }
