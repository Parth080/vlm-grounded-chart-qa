import json
import shutil

import pytest
from PIL import Image

from groundedqa.data.chartqa import iter_examples, table_digest, table_path
from groundedqa.data.leakage import audit, exclusions
from groundedqa.images import dhash

from conftest import draw_bar_chart, write_table


def examples(root):
    return list(iter_examples(root, revision="rev", check_counts=False))


def hashes(root, exs):
    return {e.source_id: dhash(root / e.image_path, 16) for e in exs}


def tables(root, exs):
    return {
        e.source_id: table_digest(table_path(root, e.split, e.image_path.rsplit("/", 1)[1]))
        for e in exs
    }


def add_question(root, split, imgname):
    f = root / split / f"{split}_human.json"
    rows = json.loads(f.read_text())
    rows.append({"imgname": imgname, "query": "Added question?", "label": "1"})
    f.write_text(json.dumps(rows))


def test_clean_fixture_has_no_leaks(fake_chartqa):
    exs = examples(fake_chartqa)
    report = audit(
        exs, hashes(fake_chartqa, exs), content={"same_data_table": tables(fake_chartqa, exs)}
    )
    assert report.clean
    assert report.near_duplicates == []
    assert report.n_examples == {"train": 4, "val": 2, "test": 2}
    assert report.n_sources == {"train": 2, "val": 1, "test": 1}
    assert exclusions(report) == {}


def test_detects_same_chart_id_in_two_splits(fake_chartqa):
    draw_bar_chart(fake_chartqa / "test" / "png" / "a.png", [1, 2])
    add_question(fake_chartqa, "test", "a.png")
    report = audit(examples(fake_chartqa))
    assert not report.clean
    assert report.shared_source_ids == ["chartqa:a"]
    with pytest.raises(ValueError, match="cannot be resolved"):
        exclusions(report)


def test_detects_identical_bytes_under_a_new_name(fake_chartqa):
    shutil.copy(fake_chartqa / "train" / "png" / "a.png", fake_chartqa / "test" / "png" / "z.png")
    add_question(fake_chartqa, "test", "z.png")
    report = audit(examples(fake_chartqa))
    assert not report.clean
    assert report.shared_digests[0]["members"] == ["test:chartqa:z", "train:chartqa:a"]


def test_detects_rerendered_chart_by_its_data_table(fake_chartqa):
    # Same data as train/a.png drawn at another size: different bytes, same table.
    draw_bar_chart(fake_chartqa / "test" / "png" / "r.png", [3, 7, 2], size=(400, 300))
    write_table(fake_chartqa / "test" / "tables" / "r.csv", [3, 7, 2])
    add_question(fake_chartqa, "test", "r.png")
    exs = examples(fake_chartqa)
    report = audit(exs, content={"same_data_table": tables(fake_chartqa, exs)})
    assert report.shared_digests == []
    assert not report.clean
    assert report.shared_content[0]["members"] == ["test:chartqa:r", "train:chartqa:a"]


def test_flags_resized_copy_as_near_duplicate_only(fake_chartqa):
    with Image.open(fake_chartqa / "train" / "png" / "a.png") as im:
        im.resize((300, 225)).save(fake_chartqa / "test" / "png" / "y.png")
    add_question(fake_chartqa, "test", "y.png")
    exs = examples(fake_chartqa)
    report = audit(exs, hashes(fake_chartqa, exs))
    assert report.clean  # no table for y.png, different bytes and ID: not a hard leak...
    pairs = [(p["a"], p["b"]) for p in report.near_duplicates]
    assert pairs == [("test:chartqa:y", "train:chartqa:a")]  # ...but listed for review


def test_exclusions_keep_test_and_drop_lower_priority_copies(fake_chartqa):
    shutil.copy(fake_chartqa / "train" / "png" / "a.png", fake_chartqa / "test" / "png" / "z.png")
    shutil.copy(fake_chartqa / "train" / "png" / "b.png", fake_chartqa / "val" / "png" / "v.png")
    add_question(fake_chartqa, "test", "z.png")
    add_question(fake_chartqa, "val", "v.png")
    report = audit(examples(fake_chartqa))
    assert exclusions(report) == {
        "train:chartqa:a": "same_image_bytes as test",
        "train:chartqa:b": "same_image_bytes as val",
    }


def test_pairwise_groups_count_as_hard_leaks():
    report = audit([])
    report.add_groups(
        "same_title_and_values",
        [["val:chartqa:p", "train:chartqa:q"], ["train:chartqa:x", "train:chartqa:y"]],
    )
    assert not report.clean
    assert report.shared_content == [
        {"check": "same_title_and_values", "members": ["train:chartqa:q", "val:chartqa:p"]}
    ]  # the train-only group is not a cross-split leak
    assert exclusions(report) == {"train:chartqa:q": "same_title_and_values as val"}
