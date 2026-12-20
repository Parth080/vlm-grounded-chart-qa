import json

import pytest

from groundedqa.dpo import ABSTAIN_REPLY, build_pairs, dpo_loss, looks_like_probe, select_pool
from groundedqa.prompting import target_text
from groundedqa.schema import Evidence, Example

SHA = "0" * 64


def ex(eid, question="What was it in 2019?", probe=None, evidence=True):
    return Example(
        example_id=eid,
        dataset="chartqa",
        dataset_revision="r",
        source_id="chartqa:" + eid,
        image_path="a.png",
        image_sha256=SHA,
        split="train",
        question=question,
        answers=() if probe else ("1",),
        answerable=not probe,
        question_source="generated" if probe else "human",
        probe_category=probe,
        parent_id=eid.removesuffix("-p") if probe else None,
        evidence=(Evidence("", "2019", "1"),) if (evidence and not probe) else (),
        evidence_method="single_cell_lookup/v1" if (evidence and not probe) else None,
    )


def score(answered=False, abstained=False, correct=False, evidence=None, parse_ok=True):
    return {
        "answered": answered,
        "abstained": abstained,
        "correct_reference": correct,
        "evidence_correct": evidence,
        "parse_ok": parse_ok,
    }


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What was the value in Jul 2015?", True),
        ("How many fans as of June 2020?", True),
        ("What was the price in Q3 2017?", True),
        ("What was the rate on the 19th of March 2020?", True),
        ("What will it reach by 2050?", True),
        ("What was it in 2005?", True),
        ("What was the value in 2019?", False),
        ("What may happen to sales in 2019?", False),  # "may" without a number is not a month
    ],
)
def test_looks_like_probe(question, expected):
    assert looks_like_probe(question) is expected


def test_pool_excludes_sft_examples_and_meets_quotas():
    examples = [ex(f"a{i}") for i in range(20)]
    examples += [ex(f"a{i}-p", probe="absent_year") for i in range(10)]
    examples += [
        ex(f"m{i}", question=f"Value in May {2010 + i}?", evidence=False) for i in range(5)
    ]
    pool = select_pool(examples, {"a0-p", "a1"}, {"absent_year": 4}, 5, 3, seed=1)
    ids = [e.example_id for e in pool]
    assert "a0-p" not in ids and "a1" not in ids
    assert sum(e.probe_category == "absent_year" for e in pool) == 4
    assert sum(e.example_id.startswith("m") for e in pool) == 3
    with pytest.raises(ValueError):
        select_pool(examples, set(), {"absent_year": 50}, 0, 0, seed=1)


def test_pair_kinds():
    parent, probe_hit, probe_ok = (
        ex("a1"),
        ex("a2-p", probe="absent_year"),
        ex("a1-p", probe="absent_year"),
    )
    like_ok, like_refused = (
        ex("m1", "In May 2021?", evidence=False),
        ex("m2", "In Q2 2020?", evidence=False),
    )
    labeled_wrong, labeled_right = ex("a3"), ex("a4")
    pool = [probe_hit, probe_ok, like_ok, like_refused, labeled_wrong, labeled_right]
    by_id = {e.example_id: e for e in pool + [parent]}
    replies = {e.example_id: f"reply-{e.example_id}" for e in pool}
    replies["m2"] = ABSTAIN_REPLY
    replies["m1"] = '{"answer": "1", "abstain": false, "evidence": []}'  # exactly right
    scores = {
        "a2-p": score(answered=True),
        "a1-p": score(abstained=True),
        "m1": score(answered=True, correct=True),
        "m2": score(abstained=True),
        "a3": score(answered=True, correct=False, evidence=False),
        "a4": score(answered=True, correct=True, evidence=True),
    }
    pairs, skipped = build_pairs(pool, by_id, replies, scores, {"absent_year": 5}, seed=1)
    got = {p.example_id: p for p in pairs}
    assert got["a2-p"].kind == "probe_own" and got["a2-p"].rejected == "reply-a2-p"
    assert got["a2-p"].chosen == ABSTAIN_REPLY
    assert got["a1-p"].kind == "probe_tempting" and got["a1-p"].rejected == target_text(parent)
    assert got["m1"].kind == "answer_not_refuse" and got["m1"].chosen == replies["m1"]
    assert got["m1"].rejected == ABSTAIN_REPLY
    assert got["m2"].kind == "answer_not_refuse" and got["m2"].chosen == target_text(like_refused)
    assert got["a3"].kind == "answer_own" and got["a3"].chosen == target_text(labeled_wrong)
    assert "a4" not in got and skipped == {"labeled question already right": 1}
    assert json.loads(ABSTAIN_REPLY) == {"answer": None, "abstain": True, "evidence": []}


def test_tempting_pairs_are_capped():
    pool = [ex(f"a{i}-p", probe="absent_year") for i in range(6)]
    by_id = {e.example_id: e for e in pool} | {f"a{i}": ex(f"a{i}") for i in range(6)}
    scores = {e.example_id: score(abstained=True) for e in pool}
    replies = {e.example_id: ABSTAIN_REPLY for e in pool}
    pairs, skipped = build_pairs(pool, by_id, replies, scores, {"absent_year": 2}, seed=1)
    assert len(pairs) == 2 and skipped["probe_tempting over cap (absent_year)"] == 4


def test_dpo_loss_prefers_chosen_and_nll_term():
    torch = pytest.importorskip("torch")
    ref = torch.tensor([-5.0, -5.0])
    even = dpo_loss(torch.tensor([-5.0, -5.0]), ref, beta=0.1)[0]
    better = dpo_loss(torch.tensor([-4.0, -8.0]), ref, beta=0.1)[0]
    assert even.item() == pytest.approx(0.6931, abs=1e-4)  # log 2 when policy == reference
    assert better.item() < even.item()
    with_nll = dpo_loss(torch.tensor([-4.0, -8.0]), ref, 0.1, torch.tensor([4.0, 4.0]), 1.0)[0]
    assert with_nll.item() == pytest.approx(better.item() + 1.0)  # mean NLL per chosen token


def test_exact_answer_is_stricter_than_relaxed():
    from groundedqa.dpo import exact_answer

    reply = '{"answer": "%s", "abstain": false, "evidence": []}'
    assert exact_answer(reply % "1,890", ["1890"])
    assert exact_answer(reply % "45%", ["45"])
    assert exact_answer(reply % "Venezuela", ["venezuela"])
    assert not exact_answer(reply % "1836", ["1890"])  # within 5%: relaxed-correct, not exact
    assert not exact_answer(ABSTAIN_REPLY, ["1890"])


def test_near_miss_and_year_end_probe():
    near = ex("m3", "Value in May 2021?")  # evidence-labeled
    year_end = ex("a5-p", "What was it by the end of December 2021?", probe="absent_granularity")
    pool = [near, year_end]
    by_id = {e.example_id: e for e in pool} | {"a5": ex("a5")}
    replies = {
        "m3": '{"answer": "0.98", "abstain": false, "evidence": []}',
        "a5-p": '{"answer": "1", "abstain": false, "evidence": []}',
    }
    scores = {"m3": score(answered=True, correct=True), "a5-p": score(answered=True)}
    pairs, skipped = build_pairs(pool, by_id, replies, scores, {}, seed=1)
    assert [(p.example_id, p.kind) for p in pairs] == [("m3", "answer_own")]
    assert pairs[0].chosen == target_text(near) and pairs[0].rejected == replies["m3"]
    assert skipped == {"granularity probe naming the end of a year": 1}


def test_measure_word_questions_get_matched_pairs():
    from groundedqa.dpo import has_measure_word

    assert has_measure_word("What was Chrysler's net income in 2012?")
    assert not has_measure_word("How many incomes were reported?")
    q = ex("r1", "What was the company's revenue in 2019?")
    reply = '{"answer": "1", "abstain": false, "evidence": []}'
    pairs, _ = build_pairs(
        [q], {"r1": q}, {"r1": reply}, {"r1": score(answered=True, correct=True)}, {}, seed=1
    )
    assert [(p.kind, p.chosen, p.rejected) for p in pairs] == [
        ("answer_not_refuse", reply, ABSTAIN_REPLY)
    ]
