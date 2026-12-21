from groundedqa.data.charts import (
    ChartInfo,
    describe,
    is_year_axis,
    make_chart_swaps,
    measure_words,
)
from groundedqa.schema import Evidence, Example

SHA = "0" * 64


def ann(y_label=None, title=None, x_values=None, legend=None):
    g = {}
    if y_label:
        g["y_axis"] = {"label": {"text": y_label}}
    if title:
        g["title"] = {"text": title}
    if x_values:
        g["x_axis"] = {"major_labels": {"values": x_values}}
    if legend:
        g["legend"] = {"items": [{"label": {"text": t}} for t in legend]}
    return {"general_figure_info": g}


def test_describe_statista_years_and_series():
    header = ["Characteristic", "0-14 years", "15-64 years"]
    rows = [["2019", "14", "66"], ["2010*", "15", "67"]]
    text = describe(header, rows, ann(y_label="Share of total population"), "statista")
    assert text == "Share of total population; 2010, 2019; series: 0-14 years, 15-64 years"


def test_describe_labels_are_shortened_and_year_columns_become_a_range():
    rows = [[c, "1"] for c in ["A", "B", "C", "D", "E"]]
    header = ["Country", "1990", "1995", "2000"]
    text = describe(header, rows, ann(title="Poverty rate"), "oecd")
    assert text == "Poverty rate; A, B, C, ... (5 in all); 1990, 1995, 2000"


def test_describe_pew_uses_axis_labels_and_legend():
    a = ann(title="Views of China", x_values=["2005", "2015"], legend=["Favorable", "Unfavorable"])
    text = describe(["x", "y"], [["garbled", "1"]], a, "pew")
    assert text == "Views of China; 2005, 2015; series: Favorable, Unfavorable"


def test_year_axis():
    assert is_year_axis(["2019", "2020*", "FY 2018", "2019/20"])
    assert not is_year_axis(["2019", "Q1 2020"])
    assert not is_year_axis(["2019"])


def parent(eid, sid, question, category):
    return Example(
        example_id=eid,
        dataset="chartqa",
        dataset_revision="r",
        source_id=sid,
        image_path=f"train/png/{sid}.png",
        image_sha256=SHA,
        split="train",
        question=question,
        answers=("5",),
        answerable=True,
        question_source="human",
        evidence=(Evidence("", category, "5"),),
        evidence_method="single_cell_lookup/v1",
    )


def info(sid, label, words, year_axis=True):
    return ChartInfo(
        sid, "train", "statista", f"train/png/{sid}.png", "1" * 64, words, measure_words(label),
        year_axis,
    )  # fmt: skip


def test_chart_swap_keeps_question_and_needs_absent_category():
    charts = {
        "a": info("a", "Revenue in million euros", " revenue million euros 2019 2020 "),
        "b": info("b", "Revenue in million euros", " revenue million euros 2011 2012 "),
        "c": info("c", "Revenue in million euros", " revenue million euros 2020 2021 "),
        "d": info("d", "Number of births", " number births 2001 2002 "),
    }
    p = parent("q1", "a", "What was the revenue in 2020?", "2020")
    (swap,) = make_chart_swaps([p], charts)
    assert swap.question == p.question and swap.source_id == "b"  # c shows 2020, d is unlike
    assert swap.image_path == "train/png/b.png" and swap.image_sha256 == "1" * 64
    assert not swap.answerable and swap.probe_category == "chart_swap" and swap.parent_id == "q1"
    assert swap.example_id == "q1-pw"


def test_chart_swap_label_category_rejects_shared_words():
    charts = {
        "a": info("a", "Share of respondents", " share respondents used internet banking ", False),
        "b": info("b", "Share of respondents", " share respondents internet banking atm ", False),
    }
    p = parent(
        "q1", "a", "How many used the internet for banking?", "Used the internet for banking"
    )
    assert make_chart_swaps([p], charts) == []


def test_short_years_and_placeholder_labels():
    rows = [["'20", "5"], ["'98", "4"]]
    assert describe(["Characteristic", "Characteristic.1"], rows, None, "statista") == "1998, 2020"
    assert is_year_axis(["'19", "'20*"])


def test_year_gaps_are_not_hidden_by_a_range():
    rows = lambda ys: [[str(y), "1"] for y in ys]  # noqa: E731
    assert describe(["c", "v"], rows([2017, 2020, 2025]), None, "statista") == "v; 2017, 2020, 2025"
    many = [1985, 2000, 2004, 2013, 2014, 2015, 2016]
    expected = "v; 1985-2016 (7 years, not every year)"
    assert describe(["c", "v"], rows(many), None, "statista") == expected
