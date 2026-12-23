"""Build the SFT v4 training mix and the check texts its prompt/v5 replies start with.

    uv run python scripts/build_v4_mix.py

The mix is every kept written unit (unanswerable question, its close answerable question and its
twin; data/written/written_train.jsonl, made into examples by prepare_chartqa.py) plus the replay
examples (scripts/select_replay.py) minus questions flagged as garbled.

Check texts (groundedqa.data.checks): `needs` comes from the writer (written units), from an agent
working from the question alone (replay; NEEDS_GUIDE.md), or for a template probe from its parent's
with the swapped term replaced. `chart_has` is the chart's description plus a clause:
    unanswerable written question   the writer's "missing" text ("no split by gender")
    template probe or chart swap     "no <term>", the term the probe asks about that is not shown
    answerable with evidence         "shows <category>" or "shows <category> for <series>"
    other answerable questions       no clause

Outputs:
    data/checks/sft_v4_train_ids.txt   the mix, in a fixed shuffled order
    data/checks/checks.jsonl           check texts for every example in the mix
    data/checks/sft_v4_mix.json        counts by kind, answerability and clause
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from groundedqa.data.charts import load_summaries
from groundedqa.data.checks import CHECK_VERSION, chart_has, validate
from groundedqa.inference import load_split

SEED = 0


def swapped_terms(parent_q: str, probe_q: str) -> tuple[str, str] | None:
    """(old, new): the one span where a probe's question differs from its parent's."""
    a, b = parent_q.split(), probe_q.split()
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    if i + j == len(a) and j:  # an insertion ("February 2019" for "2019"): include the next word
        j -= 1
    old, new = " ".join(a[i : len(a) - j]), " ".join(b[i : len(b) - j])
    strip = "?.,;:!"
    old, new = old.strip(strip), new.strip(strip)
    return (old, new) if new else None


def evidence_clause(ex) -> str:
    if not ex.evidence:
        return ""
    e = ex.evidence[0]
    return f"shows {e.category}" + (f" for {e.series}" if e.series else "")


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
        "--summaries",
        default="data/charts/chart_summaries.jsonl",
        help="chart descriptions used to build each reply's chart_has text",
    )
    ap.add_argument(
        "--written",
        type=Path,
        default=Path("data/written/written_train.jsonl"),
        help="verified question twins from assemble_written.py",
    )
    ap.add_argument(
        "--work",
        type=Path,
        default=Path("artifacts/written"),
        help="working directory holding the replay selection",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/checks"),
        help="where to write the training mix, its ID list and the check texts",
    )
    args = ap.parse_args()

    train = {e.example_id: e for e in load_split(args.examples, args.manifest, "train")}
    summaries = load_summaries(args.summaries)
    needs = {}
    for p in sorted((args.work / "needs").glob("out-*.jsonl")):
        for r in map(json.loads, p.open(encoding="utf-8")):
            needs[r["example_id"]] = r["needs"].strip()
    garbled = set((args.work / "needs" / "garbled.txt").read_text().split())

    checks: dict[str, dict] = {}
    clause_kind: Counter = Counter()
    dropped: Counter = Counter()

    # Written units: the writer's needs; "missing" for the unanswerable question.
    for row in map(json.loads, args.written.open(encoding="utf-8")):
        base = f"chartqa-train-w-{row['unit_id']}"
        for part, suffix in (("x_answerable", "a"), ("x_unanswerable", "u"), ("y_twin", "t")):
            if part not in row:
                continue
            ex = train[f"{base}-{suffix}"]
            clause = (
                row[part].get("missing", "") if part == "x_unanswerable" else evidence_clause(ex)
            )
            checks[ex.example_id] = {
                "needs": row[part]["needs"],
                "chart_has": chart_has(summaries[ex.source_id], clause),
            }
            clause_kind["written " + ("no" if part == "x_unanswerable" else "shows")] += 1

    # Replay: agent-written needs; probes take their parent's with the swapped term replaced.
    replay = (args.work / "replay_ids.txt").read_text().split()
    for i in replay:
        ex = train[i]
        if i in garbled or (ex.parent_id and ex.parent_id in garbled):
            dropped["garbled question"] += 1
            continue
        if ex.answerable:
            clause = evidence_clause(ex)
            checks[i] = {"needs": needs[i], "chart_has": chart_has(summaries[ex.source_id], clause)}
            clause_kind["replay " + ("shows" if clause else "none")] += 1
            continue
        parent = train[ex.parent_id]
        if ex.probe_category == "chart_swap":
            term, need = parent.evidence[0].category.rstrip(" *"), needs[parent.example_id]
        else:
            swap = swapped_terms(parent.question, ex.question)
            if swap is None:
                dropped["no swapped term"] += 1
                continue
            old, term = swap
            pattern = re.compile(r"(?<![\w])" + re.escape(old) + r"(?![\w])", re.IGNORECASE)
            need, n = pattern.subn(term, needs[parent.example_id])
            if n != 1:
                dropped["parent needs lacks the swapped term"] += 1
                continue
        checks[i] = {"needs": need, "chart_has": chart_has(summaries[ex.source_id], f"no {term}")}
        clause_kind["replay probe no"] += 1

    bad = {i: p for i, c in checks.items() if (p := validate(c))}
    for i in bad:
        del checks[i]
    dropped["check text too long or malformed"] += len(bad)

    ids = sorted(checks)
    random.Random(SEED).shuffle(ids)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sft_v4_train_ids.txt").write_text("\n".join(ids) + "\n")
    with (args.out / "checks.jsonl").open("w", encoding="utf-8") as f:
        for i in sorted(checks):
            f.write(json.dumps({"example_id": i, **checks[i]}, ensure_ascii=False) + "\n")
    mix = [train[i] for i in ids]
    summary = {
        "check_version": CHECK_VERSION,
        "examples": len(mix),
        "answerable": sum(e.answerable for e in mix),
        "unanswerable": sum(not e.answerable for e in mix),
        "by_kind": dict(
            sorted(
                Counter(e.probe_category or f"answerable/{e.question_source}" for e in mix).items()
            )
        ),
        "clauses": dict(clause_kind),
        "dropped": dict(dropped),
    }
    (args.out / "sft_v4_mix.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
