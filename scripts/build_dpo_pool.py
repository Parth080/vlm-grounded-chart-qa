"""Choose the DPO pool: training questions the SFT model never saw (runs locally, no GPU).

    uv run python scripts/build_dpo_pool.py --config configs/dpo_v1.yaml

Writes data/dpo/pool_ids.txt (evaluated by the SFT model on a GPU) and data/dpo/pool.json
(counts and provenance). absent_currency probes exist only in val and test, so they stay held
out of DPO as well.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from groundedqa.config import load_config
from groundedqa.dpo import looks_like_probe, select_pool
from groundedqa.inference import load_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--config",
        required=True,
        type=Path,
        help="DPO config; its training questions are excluded from the pool",
    )
    args = ap.parse_args()
    _, cfg = load_config(args.config)
    p = cfg["pool"]
    sft_ids = Path(p["sft_train_ids"])
    exclude = set(sft_ids.read_text().split())
    examples = load_split(p["examples"], p["manifest"], "train")
    pool = select_pool(
        examples,
        exclude,
        n_probes=p["n_probes"],
        n_labeled=p["n_labeled"],
        n_probe_like=p["n_probe_like"],
        seed=p["seed"],
    )
    if leaked := sorted(e.example_id for e in pool if e.example_id in exclude):
        raise SystemExit(f"pool overlaps the SFT training set: {leaked[:5]}")
    out = Path(p["ids_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(e.example_id for e in pool) + "\n")

    def kind(e):
        if e.probe_category:
            return e.probe_category
        return "real, probe-like wording" if looks_like_probe(e.question) else "real, labeled"

    meta = {
        "examples": len(pool),
        "by_kind": dict(sorted(Counter(kind(e) for e in pool).items())),
        "excluded_sft_examples": len(exclude),
        "sft_run": sft_ids.parent.name,
        "seed": p["seed"],
    }
    (out.parent / "pool.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
