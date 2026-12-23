"""Pick the existing ChartQA examples that join the written twins in the SFT v4 mix.

    uv run python scripts/select_replay.py

SFT v4 continues from the SFT v2 adapter. Replay uses new examples: real questions, real
questions worded like probes, and template probes with the new reply format. Each chart swap
keeps its answerable parent even if SFT v2 trained on that parent, so the same question appears
with both charts.

Outputs (in artifacts/written/):
    replay_ids.txt      the chosen example IDs
    needs_tasks.jsonl   the answerable ones, whose "needs" text an agent writes (NEEDS_GUIDE.md);
                        a probe's "needs" is its parent's with the swapped term replaced
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from groundedqa.dpo import looks_like_probe
from groundedqa.inference import load_split

SEED = 0
ANSWERABLE = {  # (question_source, has evidence): count
    ("machine", True): 350,
    ("human", True): 150,
    ("human", False): 300,
    ("machine", False): 150,
}
N_PROBE_LIKE = 200
PROBES = {
    "absent_year": 120,
    "absent_granularity": 100,
    "absent_country": 80,
    "absent_metric": 150,
    "chart_swap": 150,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--examples",
        default="artifacts/data/chartqa/examples.jsonl",
        help="canonical ChartQA records from prepare_chartqa.py",
    )
    ap.add_argument(
        "--manifest",
        default="data/manifests/chartqa_splits.csv",
        help="split manifest, used to drop charts excluded for leakage",
    )
    ap.add_argument(
        "--seen",
        default="artifacts/runs/sft-v2-20261220T174348Z/train_ids.txt",
        help="IDs an earlier run already trained on; replay is drawn from the rest",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/written"),
        help="where to write the selected replay IDs",
    )
    args = ap.parse_args()

    rng = random.Random(SEED)
    train = load_split(args.examples, args.manifest, "train")
    by_id = {e.example_id: e for e in train}
    seen = set(Path(args.seen).read_text().split())
    pool = sorted((e for e in train if e.example_id not in seen), key=lambda e: e.example_id)

    chosen: dict[str, None] = {}
    for cat, n in PROBES.items():
        group = [e for e in pool if e.probe_category == cat and e.parent_id in by_id]
        for e in rng.sample(group, n):
            chosen[e.example_id] = None
            if cat == "chart_swap":
                chosen[e.parent_id] = None  # the twin: same question, chart that answers it
    real = [e for e in pool if e.answerable and e.example_id not in chosen]
    probe_like = [e for e in real if looks_like_probe(e.question)]
    for e in rng.sample(probe_like, N_PROBE_LIKE):
        chosen[e.example_id] = None
    for (source, has_ev), n in ANSWERABLE.items():
        group = [
            e
            for e in real
            if e.question_source == source
            and bool(e.evidence) == has_ev
            and e.example_id not in chosen
            and not looks_like_probe(e.question)
        ]
        for e in rng.sample(group, n):
            chosen[e.example_id] = None

    ids = list(chosen)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replay_ids.txt").write_text("\n".join(ids) + "\n")
    # "needs" is written for every answerable example and every probe parent (in or out of the mix)
    needs_ids = {i for i in ids if by_id[i].answerable}
    needs_ids |= {by_id[i].parent_id for i in ids if not by_id[i].answerable}
    with (args.out / "needs_tasks.jsonl").open("w", encoding="utf-8") as f:
        for i in sorted(needs_ids):
            f.write(json.dumps({"example_id": i, "question": by_id[i].question}) + "\n")
    n_ans = sum(by_id[i].answerable for i in ids)
    print(f"{len(ids)} replay examples ({n_ans} answerable, {len(ids) - n_ans} probes)")
    print(f"{len(needs_ids)} questions need a 'needs' text")


if __name__ == "__main__":
    main()
