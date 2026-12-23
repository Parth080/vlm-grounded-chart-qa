"""Convert ChartQA to canonical records, write the split manifest and run the leakage audit.

    uv run python scripts/prepare_chartqa.py --root "artifacts/raw/chartqa/ChartQA Dataset"

Outputs:
    artifacts/data/chartqa/examples.jsonl  canonical records (untracked: contains dataset text)
    data/manifests/chartqa_splits.csv      IDs, split, chart ID, question source, image SHA-256
    data/manifests/chartqa_audit.json      counts, manifest digest and leakage findings
    data/charts/chart_summaries.jsonl      what each kept chart visibly shows (prompt/v4 replies)
    artifacts/runs/<run_id>/run.json       run manifest
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from groundedqa.data import chartqa, charts, evidence, probes
from groundedqa.data.leakage import audit, exclusions
from groundedqa.images import dhash
from groundedqa.runs import Run, sha256_bytes
from groundedqa.schema import write_jsonl

HASH_SIZE = 16  # 256-bit dHash
NEAR_DUP_THRESHOLD = 6  # bits
TITLE_MIN_AGREEMENT = 0.5  # share of table cells that must match for same-title charts


def label_evidence(root: Path, examples) -> list:
    """Attach single-cell evidence labels where the labeling rule applies."""
    tables: dict[str, tuple[list[str], list[list[str]]]] = {}
    out = []
    for e in examples:
        if e.source_id not in tables:
            name = e.image_path.rsplit("/", 1)[1]
            tables[e.source_id] = evidence.read_raw_table(chartqa.table_path(root, e.split, name))
        ev = evidence.single_cell_evidence(
            e.question, e.answers[0], *tables[e.source_id], evidence.chart_family(e.source_id)
        )
        out.append(replace(e, evidence=ev, evidence_method=evidence.METHOD) if ev else e)
    return out


# absent_currency probes are not generated for training: they measure whether abstention
# generalizes to a kind of missing information the model was not trained on. Validation and
# test probes of the hand-reviewed types are kept only with an accepting review decision.
HELD_OUT_SPLITS = ("val", "test")
# Varied unanswerable questions written for single charts (never trained on): what the chart does
# not break down, causes, values that need other data, items beyond those shown, counterfactuals
# and outside comparisons. Each was checked against the chart's table and, where text outside the
# table could matter (OECD and OWID subtitles), against the image.
WRITTEN = {
    "val": Path("data/heldout/varied_unanswerable_val.jsonl"),
    "test": Path("data/heldout/varied_unanswerable_test.jsonl"),
}
REVIEWS = {
    "absent_metric": Path("data/reviews/metric_probes_review.jsonl"),
    "absent_currency": Path("data/reviews/currency_probes_review.jsonl"),
}


def make_probes(root: Path, parents) -> list:
    """Counterfactual probes for each evidence-labeled parent where a safe swap exists.

    The probes/v1 types (year, country) are built exactly as before. probes/v2 adds granularity
    probes (all splits) and metric probes; probes/v3 adds metric probes for training and the
    held-out currency probes (validation and test only).
    """
    charts: dict[str, tuple[str, list[str]]] = {}
    v1, v2 = [], []
    for e in parents:
        if not e.evidence:
            continue
        if e.source_id not in charts:
            name = e.image_path.rsplit("/", 1)[1]
            header, rows = evidence.read_raw_table(chartqa.table_path(root, e.split, name))
            ann = probes.load_annotation(chartqa.annotation_path(root, e.split, name))
            charts[e.source_id] = (probes.chart_words(header, rows, ann), [r[0] for r in rows if r])
        words, labels = charts[e.source_id]
        made = [probes.make_probe(e, words), None, None, None]
        made[1] = probes.make_granularity_probe(e, words, labels)
        made[2] = probes.make_metric_probe(e, words)
        if e.split in HELD_OUT_SPLITS:
            made[3] = probes.make_currency_probe(e, words)
        v1 += [made[0]] if made[0] is not None else []
        v2 += [p for p in made[1:] if p is not None]
    return v1 + apply_reviews(v2)


def written_probes(kept) -> list:
    """Examples for the written varied questions, on kept charts of their split only."""
    by_chart = {(e.split, e.source_id): e for e in kept}
    out = []
    for split, path in WRITTEN.items():
        if not path.is_file():
            continue
        for row in map(json.loads, path.open(encoding="utf-8")):
            chart = by_chart.get((split, row["source_id"]))
            if chart is None:
                missing = f"chart {row['source_id']} is not kept in {split}"
                raise SystemExit(f"{row['example_id']}: {missing}")
            out.append(
                replace(
                    chart,
                    example_id=row["example_id"],
                    question=row["question"],
                    answers=(),
                    answerable=False,
                    question_source="generated",
                    probe_category="varied_heldout",
                    parent_id=None,
                    evidence=(),
                    evidence_method=None,
                )
            )
    return out


TWINS = Path("data/written/written_train.jsonl")  # SFT v4 question twins (assemble_written.py)
TWIN_METHOD = "written_cell/v1"  # a writer named the cell; code read it; a blind verifier agreed


def written_twins(kept) -> list:
    """Three examples per written unit, on kept training charts: the unanswerable question on
    chart X (its parent is the close answerable question on X), that answerable question, and the
    answerable twin on chart Y."""
    if not TWINS.is_file():
        return []
    by_chart = {(e.split, e.source_id): e for e in kept}
    out = []
    for row in map(json.loads, TWINS.open(encoding="utf-8")):
        base = f"chartqa-train-w-{row['unit_id']}"
        for part, suffix, chart_id in (
            ("x_answerable", "a", row["x"]),
            ("x_unanswerable", "u", row["x"]),
            ("y_twin", "t", row["y"]),
        ):
            if chart_id is None:  # why units without a twin chart
                continue
            chart = by_chart.get(("train", chart_id))
            if chart is None:
                raise SystemExit(f"{base}: chart {chart_id} is not kept in train")
            q = row[part]
            answerable = part != "x_unanswerable"
            ev = q.get("evidence")
            out.append(
                replace(
                    chart,
                    example_id=f"{base}-{suffix}",
                    question=q["question"],
                    answers=(q["answer"],) if answerable else (),
                    answerable=answerable,
                    question_source="generated",
                    probe_category=None if answerable else f"written_{row['kind']}",
                    parent_id=None if answerable else f"{base}-a",
                    evidence=(evidence.Evidence(**ev),) if answerable else (),
                    evidence_method=TWIN_METHOD if answerable else None,
                )
            )
    return out


def chart_catalog(root: Path, kept) -> tuple[list[dict], dict[str, charts.ChartInfo]]:
    """Descriptions (chart_summary/v1) and chart-swap matching info for every kept chart."""
    rows, infos = [], {}
    for e in sorted(kept, key=lambda x: (x.split, x.source_id)):
        if e.source_id in infos:  # chart IDs are unique across splits
            continue
        name = e.image_path.rsplit("/", 1)[1]
        header, table = evidence.read_raw_table(chartqa.table_path(root, e.split, name))
        ann = probes.load_annotation(chartqa.annotation_path(root, e.split, name))
        family = evidence.chart_family(e.source_id)
        rows.append(
            {
                "split": e.split,
                "source_id": e.source_id,
                "summary": charts.describe(header, table, ann, family),
            }
        )
        infos[e.source_id] = charts.ChartInfo(
            source_id=e.source_id,
            split=e.split,
            family=family,
            image_path=e.image_path,
            image_sha256=e.image_sha256,
            words=probes.chart_words(header, table, ann),
            measure_words=charts.measure_words(charts.measure_label(header, ann, family)),
            year_axis=charts.is_year_axis(charts.category_labels(table, ann, family)),
        )
    return rows, infos


def apply_reviews(made: list) -> list:
    """Keep reviewed-type validation and test probes only with an accepting decision.

    Every such probe must have a decision whose question matches, or the build stops. Training
    probes of these types are generated automatically and are not reviewed.
    """
    decisions = {}
    for path in REVIEWS.values():
        if path.is_file():
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                decisions[row["example_id"]] = row
    kept, missing = [], []
    for p in made:
        if p.probe_category not in REVIEWS or p.split not in HELD_OUT_SPLITS:
            kept.append(p)
            continue
        row = decisions.get(p.example_id)
        if row is None or row["question"] != p.question:
            missing.append(p)
        elif row["decision"] == "keep":
            kept.append(p)
    if missing:
        pending = Path("artifacts/review/pending_probe_reviews.jsonl")
        pending.parent.mkdir(parents=True, exist_ok=True)
        with pending.open("w", encoding="utf-8") as f:
            for p in missing:
                parent = p.parent_id
                f.write(
                    json.dumps(
                        {
                            "example_id": p.example_id,
                            "probe_category": p.probe_category,
                            "parent_id": parent,
                            "question": p.question,
                        }
                    )
                    + "\n"
                )
        raise SystemExit(f"{len(missing)} probes need a review decision; listed in {pending}")
    return kept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="unpacked 'ChartQA Dataset' folder")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/data/chartqa"),
        help="where to write examples.jsonl and the prepared images",
    )
    ap.add_argument(
        "--manifests",
        type=Path,
        default=Path("data/manifests"),
        help="where to write the split manifest and leakage audit",
    )
    args = ap.parse_args()

    with Run(
        "prepare-chartqa",
        dataset=chartqa.REPO_ID,
        revision=chartqa.REVISION,
        license=chartqa.LICENSE,
        near_dup={"hash": f"dhash-{HASH_SIZE * HASH_SIZE}bit", "threshold": NEAR_DUP_THRESHOLD},
        title_rule={"min_value_agreement": TITLE_MIN_AGREEMENT, "min_title_words": 4},
    ) as run:
        examples = label_evidence(args.root, chartqa.iter_examples(args.root))
        n = len(examples)

        imgname = {e.source_id: e.image_path.rsplit("/", 1)[1] for e in examples}
        split_of = {e.source_id: e.split for e in examples}
        hashes = {
            sid: dhash(args.root / split_of[sid] / "png" / name, HASH_SIZE)
            for sid, name in imgname.items()
        }
        tables = {
            sid: chartqa.table_digest(chartqa.table_path(args.root, split_of[sid], name))
            for sid, name in imgname.items()
        }
        report = audit(
            examples,
            hashes,
            NEAR_DUP_THRESHOLD,
            HASH_SIZE * HASH_SIZE,
            content={"same_data_table": {sid: d for sid, d in tables.items() if d is not None}},
        )
        chart_files = {sid: (split_of[sid], name) for sid, name in imgname.items()}
        report.add_groups(
            "same_title_and_values",
            chartqa.same_title_groups(args.root, chart_files, TITLE_MIN_AGREEMENT),
        )
        excluded = exclusions(report)
        kept = [e for e in examples if f"{e.split}:{e.source_id}" not in excluded]
        summaries, infos = chart_catalog(args.root, kept)
        swaps = charts.make_chart_swaps([e for e in kept if e.evidence], infos)
        probe_rows = make_probes(args.root, kept) + swaps + written_probes(kept)
        probe_rows += written_twins(kept)
        examples = examples + probe_rows
        summaries_path = Path("data/charts/chart_summaries.jsonl")
        summaries_path.parent.mkdir(parents=True, exist_ok=True)
        with summaries_path.open("w", encoding="utf-8") as f:
            for row in summaries:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_jsonl(args.out / "examples.jsonl", examples)

        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(
            [
                "example_id",
                "split",
                "source_id",
                "question_source",
                "image_sha256",
                "chart_family",
                "evidence_labeled",
                "exclude_reason",
            ]
        )
        for e in examples:
            reason = excluded.get(f"{e.split}:{e.source_id}", "")
            w.writerow(
                [
                    e.example_id,
                    e.split,
                    e.source_id,
                    e.question_source,
                    e.image_sha256,
                    evidence.chart_family(e.source_id),
                    int(bool(e.evidence)),
                    reason,
                ]
            )
        manifest = buf.getvalue().encode()
        args.manifests.mkdir(parents=True, exist_ok=True)
        manifest_path = args.manifests / "chartqa_splits.csv"
        manifest_path.write_bytes(manifest)

        def slice_counts(rows):
            return dict(sorted(Counter(f"{e.split}/{e.question_source}" for e in rows).items()))

        summary = {
            "dataset": chartqa.REPO_ID,
            "revision": chartqa.REVISION,
            "license": chartqa.LICENSE,
            "manifest": manifest_path.name,
            "manifest_sha256": sha256_bytes(manifest),
            "run_id": run.run_id,
            "policy": "Hard leaks across splits (same image bytes; same normalized data table; "
            "same title and row labels with at least half the table values equal) keep the copy "
            "in the highest-priority split (test > val > train); other copies are excluded. "
            "Near-duplicates by image hash are listed for review only.",
            "examples_by_slice": slice_counts(examples),
            "kept_examples_by_slice": slice_counts(kept),
            "tables_without_data_rows": sum(d is None for d in tables.values()),
            "evidence_labels": {
                "method": evidence.METHOD,
                "trusted_families": sorted(evidence.TRUSTED_FAMILIES),
                "labeled_by_slice": slice_counts([e for e in kept if e.evidence]),
                "questions_by_family": {
                    split: dict(
                        sorted(
                            Counter(
                                evidence.chart_family(e.source_id) for e in kept if e.split == split
                            ).items()
                        )
                    )
                    for split in ("train", "val", "test")
                },
            },
            "probes": {
                "method": probes.VERSION,
                "parents_eligible": sum(bool(e.evidence) for e in kept),
                "by_split_and_category": dict(
                    sorted(Counter(f"{e.split}/{e.probe_category}" for e in probe_rows).items())
                ),
            },
            "excluded_charts": excluded,
            "leakage": report.to_dict(),
        }
        audit_path = args.manifests / "chartqa_audit.json"
        audit_path.write_text(json.dumps(summary, indent=2) + "\n")

        run.data["inputs"] = {"root": str(args.root)}
        run.data["outputs"] = {
            "examples": str(args.out / "examples.jsonl"),
            "manifest": str(manifest_path),
            "audit": str(audit_path),
            "chart_summaries": str(summaries_path),
        }
        run.data["counts"] = {
            "examples": n,
            "images": len(imgname),
            "shared_source_ids": len(report.shared_source_ids),
            "shared_image_bytes_groups": len(report.shared_digests),
            "content_groups": dict(Counter(g["check"] for g in report.shared_content)),
            "near_duplicate_pairs_for_review": len(report.near_duplicates),
            "excluded_charts": len(excluded),
            "excluded_examples": n - len(kept),
            "probes": len(probe_rows),
        }
        run.data["manifest_sha256"] = summary["manifest_sha256"]

    print(json.dumps(run.data["counts"], indent=2))
    print(f"run: {run.dir / 'run.json'}")


if __name__ == "__main__":
    main()
