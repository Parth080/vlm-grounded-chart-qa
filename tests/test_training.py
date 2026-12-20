from groundedqa.schema import Evidence, Example
from groundedqa.training import select_sft

SHA = "0" * 64


def ex(eid, probe=None, evidence=True, source="machine"):
    return Example(
        example_id=eid,
        dataset="chartqa",
        dataset_revision="r",
        source_id="chartqa:" + eid,
        image_path="a.png",
        image_sha256=SHA,
        split="train",
        question="q?",
        answers=() if probe else ("1",),
        answerable=not probe,
        question_source="generated" if probe else source,
        probe_category=probe,
        parent_id=eid.removesuffix("-p") if probe else None,
        evidence=(Evidence("", "2019", "1"),) if (evidence and not probe) else (),
        evidence_method="single_cell_lookup/v1" if (evidence and not probe) else None,
    )


def pool():
    parents = [ex(f"a{i}") for i in range(30)]
    year = [ex(f"a{i}-p", probe="absent_year") for i in range(20)]
    gran = [ex(f"a{i}-p", probe="absent_granularity") for i in range(20, 30)]
    return parents + year + gran + [ex(f"h{i}", evidence=False, source="human") for i in range(5)]


def test_probe_quota_per_category_and_parents_included():
    chosen = select_sft(pool(), {"absent_year": 3, "absent_granularity": 4}, 0, 2, 0, seed=1)
    probes = [e for e in chosen if e.probe_category]
    assert sorted(e.probe_category for e in probes).count("absent_year") == 3
    assert sorted(e.probe_category for e in probes).count("absent_granularity") == 4
    ids = {e.example_id for e in chosen}
    assert all(p.parent_id in ids for p in probes)


def test_selection_is_deterministic():
    assert select_sft(pool(), 5, 5, 2, 0, seed=7) == select_sft(pool(), 5, 5, 2, 0, seed=7)
