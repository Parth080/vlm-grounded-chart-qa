"""Build DPO preference pairs from the SFT model's replies to the DPO pool (runs locally).

    uv run python scripts/build_dpo_pairs.py --config configs/dpo_v1.yaml \\
        --replies artifacts/runs/<dpo-v1-pool-gen run>

Writes the pairs file named in the config (one JSON object per line: example_id, kind, chosen,
rejected) and a summary next to it. Pair kinds are described in groundedqa.dpo.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from groundedqa.config import load_config
from groundedqa.dpo import build_pairs
from groundedqa.inference import load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="DPO config naming the examples and the output pair file",
    )
    ap.add_argument("--replies", required=True, type=Path, help="the pool-generation run folder")
    args = ap.parse_args()
    _, cfg = load_config(args.config)
    p, pc = cfg["pool"], cfg["pairs"]

    src = json.loads((args.replies / "run.json").read_text())
    if src["status"] != "completed":
        raise SystemExit(f"{src['run_id']} did not complete")
    replies = {
        d["example_id"]: d["raw_text"]
        for d in map(json.loads, (args.replies / "predictions.jsonl").open())
    }
    scores = {d["example_id"]: d for d in map(json.loads, (args.replies / "scores.jsonl").open())}

    examples = load_split(p["examples"], p["manifest"], "train")
    by_id = {e.example_id: e for e in examples}
    ids = Path(p["ids_file"]).read_text().split()
    if set(ids) != set(replies):
        raise SystemExit("the replies do not cover exactly the pool in the config")
    pool = [by_id[i] for i in ids]

    pairs, skipped = build_pairs(pool, by_id, replies, scores, pc["max_tempting"], pc["seed"])
    out = Path(pc["file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")

    by_kind = Counter(pr.kind for pr in pairs)
    by_kind_type = Counter(
        f"{pr.kind}/{by_id[pr.example_id].probe_category or 'real'}" for pr in pairs
    )
    summary = {
        "pairs": len(pairs),
        "by_kind": dict(sorted(by_kind.items())),
        "by_kind_and_type": dict(sorted(by_kind_type.items())),
        "skipped": dict(sorted(skipped.items())),
        "replies_run": src["run_id"],
        "replies_commit": src["git"]["commit"],
    }
    out.with_name("pairs_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
