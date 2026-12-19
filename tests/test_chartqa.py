import json
from pathlib import Path

import pytest

from groundedqa.data.chartqa import (
    iter_examples,
    read_table,
    same_title_groups,
    table_digest,
    value_agreement,
)
from groundedqa.images import sha256_file


def test_converts_every_question_with_stable_ids(fake_chartqa):
    exs = list(iter_examples(fake_chartqa, revision="rev", check_counts=False))
    assert len(exs) == 8  # 4 charts x (1 human + 1 machine)
    assert [e.example_id for e in exs[:4]] == [
        "chartqa-train-h-00000",
        "chartqa-train-h-00001",
        "chartqa-train-m-00000",
        "chartqa-train-m-00001",
    ]
    assert {e.question_source for e in exs} == {"human", "machine"}
    assert all(e.answerable and e.answers and not e.evidence for e in exs)
    assert exs == list(iter_examples(fake_chartqa, revision="rev", check_counts=False))


def test_records_image_digest_and_relative_path(fake_chartqa):
    ex = next(iter_examples(fake_chartqa, revision="rev", check_counts=False))
    assert ex.image_path == "train/png/a.png"
    assert ex.source_id == "chartqa:a"
    assert ex.image_sha256 == sha256_file(fake_chartqa / ex.image_path)


def test_human_and_machine_questions_share_the_chart_group(fake_chartqa):
    exs = [
        e
        for e in iter_examples(fake_chartqa, revision="rev", check_counts=False)
        if e.image_path.endswith("a.png")
    ]
    assert {e.question_source for e in exs} == {"human", "machine"}
    assert len({e.source_id for e in exs}) == 1


def test_missing_image_fails_loudly(fake_chartqa):
    (fake_chartqa / "val" / "png" / "c.png").unlink()
    with pytest.raises(FileNotFoundError, match="c.png"):
        list(iter_examples(fake_chartqa, revision="rev", check_counts=False))


def test_count_check_rejects_a_partial_release(fake_chartqa):
    with pytest.raises(ValueError, match="expected 7398 questions"):
        list(iter_examples(fake_chartqa, revision="rev"))


def test_rejects_answerable_rows_without_label(fake_chartqa):
    f = fake_chartqa / "test" / "test_human.json"
    rows = json.loads(f.read_text())
    rows[0]["label"] = " "
    f.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="accepted answer is empty"):
        list(iter_examples(fake_chartqa, revision="rev", check_counts=False))


def test_table_digest_ignores_spacing_case_and_blank_rows(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    c = tmp_path / "c.csv"
    a.write_text("Year,Revenue\n2019,42.3\n2020,40\n")
    b.write_text("year , REVENUE\n\n 2019,42.3 \n2020,40\n")
    c.write_text("Year,Revenue\n2019,42.3\n2020,41\n")
    assert table_digest(a) == table_digest(b)
    assert table_digest(a) != table_digest(c)


def test_table_digest_is_none_without_data_rows(tmp_path):
    t = tmp_path / "t.csv"
    t.write_text("Year,Revenue\n\n")
    assert table_digest(t) is None


def _chart(root, split, name, title, rows):
    (root / split / "annotations").mkdir(parents=True, exist_ok=True)
    (root / split / "tables").mkdir(parents=True, exist_ok=True)
    ann = {"general_figure_info": {"title": {"text": title}}}
    (root / split / "annotations" / f"{Path(name).stem}.json").write_text(json.dumps(ann))
    lines = ["Entity,Worse,Better", *(f"{k},{a},{b}" for k, a, b in rows)]
    (root / split / "tables" / f"{Path(name).stem}.csv").write_text("\n".join(lines))
    return f"chartqa:{Path(name).stem}", (split, name)


def test_same_title_groups_tolerates_extraction_errors(tmp_path):
    title = "Many say finances have worsened..."
    charts = dict(
        [
            _chart(
                tmp_path,
                "train",
                "1.png",
                title,
                [("Greece", 87, 7), ("Italy", 72, 10), ("Spain", 62, 24)],
            ),
            # Same chart, table extracted with errors: a missing value and a misread decimal.
            _chart(
                tmp_path,
                "val",
                "2.png",
                title + " .",
                [("Greece", 87, 7), ("Italy", "nan", 10), ("Spain", 6.2, 24)],
            ),
        ]
    )
    assert same_title_groups(tmp_path, charts) == [["train:chartqa:1", "val:chartqa:2"]]


def test_same_title_groups_keeps_different_surveys_apart(tmp_path):
    title = "Strong support for the army plan"
    charts = dict(
        [
            _chart(tmp_path, "train", "1.png", title, [("Support", 80, 0), ("Oppose", 17, 0)]),
            _chart(tmp_path, "test", "2.png", title, [("Support", 85, 1), ("Oppose", 13, 2)]),
        ]
    )
    assert same_title_groups(tmp_path, charts) == []


def test_same_title_groups_skips_short_titles(tmp_path):
    rows = [("A", 1, 2), ("B", 3, 4)]
    charts = dict(
        [
            _chart(tmp_path, "train", "1.png", "Sales", rows),
            _chart(tmp_path, "test", "2.png", "Sales", rows),
        ]
    )
    assert same_title_groups(tmp_path, charts) == []


def test_value_agreement_ignores_column_order(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("Year,Favor,Oppose\n2008,50,0\n2010,52,0\n")
    b.write_text("Year,Oppose,Favor\n2008,0,50\n2010,0,52\n")
    assert value_agreement(read_table(a), read_table(b)) == 1.0
    b.write_text("Year,Oppose,Favor\n2008,0,50\n2010,0,99\n")
    assert value_agreement(read_table(a), read_table(b)) == 0.75


def test_value_agreement_survives_misread_headers(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("Entity,Not at all,Not too,Somewhat,Very\nGermany,15,30,37,15\nUS,5,8,29,56\n")
    b.write_text("Entity,Not at all,Somewhat,Somewhat.1,Very\nGermany,15,30,37,15\nUS,5,8,29,56\n")
    assert value_agreement(read_table(a), read_table(b)) == 1.0
