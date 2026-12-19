from groundedqa.data.probes import chart_words, make_probe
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
