"""Export this project's ChartQA additions as a Hugging Face dataset folder (and optionally upload).

    uv run python scripts/export_hf_dataset.py --out artifacts/hf_dataset
    uv run python scripts/export_hf_dataset.py --out artifacts/hf_dataset --upload REPO_ID

Exported (only what this project adds; ChartQA itself is not re-uploaded):
    probes.jsonl            counterfactual (unanswerable) questions with their parent IDs
    evidence_labels.jsonl   single-value evidence labels (charts kept after leakage exclusions)
    splits.csv              split manifest with leakage exclusions and chart publisher
    audit.json              leakage audit, label and probe counts
    README.md               dataset card
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from groundedqa.data import chartqa
from groundedqa.schema import read_examples

CARD = """---
license: gpl-3.0
language:
- en
pretty_name: ChartQA grounding additions (evidence labels and counterfactual probes)
task_categories:
- visual-question-answering
tags:
- chartqa
- charts
- hallucination
- abstention
configs:
- config_name: probes
  data_files:
  - split: train
    path: probes.jsonl
- config_name: evidence_labels
  data_files:
  - split: train
    path: evidence_labels.jsonl
---

# ChartQA grounding additions

Additions to [ChartQA](https://github.com/vis-nlp/ChartQA) (Masry et al., 2022) for testing whether
a vision-language model answers from the chart, cites what it read, and declines when the chart
does not contain the answer. Built by the
[vlm-grounded-chart-qa](https://github.com/Parth080/vlm-grounded-chart-qa) project.

ChartQA images and original questions are **not** included. Records carry IDs, image paths and
image SHA-256 digests that join to the original release, `ChartQA Dataset.zip` in
[`ahmed-masry/ChartQA`](https://huggingface.co/datasets/ahmed-masry/ChartQA) at revision
`{revision}`. An ID such as `chartqa-test-h-00042` means split `test`, the human-written question
file (`m` = machine-generated), row 42 in file order.

## Files

| File | Rows | Contents |
|---|---|---|
| `probes.jsonl` | {n_probes:,} | Unanswerable questions made by swapping the year or country in an answerable lookup question for one absent from the chart. `parent_id` is the answerable original. |
| `evidence_labels.jsonl` | {n_evidence:,} | The single table cell (series, category, value) a lookup question's answer is read from. |
| `splits.csv` | {n_split_rows:,} | Every question and probe: split, chart ID, publisher, whether it has an evidence label, and a leakage exclusion reason if any. |
| `audit.json` | | Leakage audit details and all counts. |

## Counts

Probes by split and type:

{probe_table}

Evidence labels by split: {evidence_counts}.

## How the data was made

- **Leakage:** the official ChartQA splits contain the same chart in more than one split under different file names. Checks on image bytes, data tables, and title plus table values found 23 such charts. Copies in train/val are excluded (`exclude_reason`), and the official test split is unchanged.
- **Evidence labels** (`single_cell_lookup/v1`): only for Statista, Our World in Data and OECD charts, whose tables are the original data. Pew tables were extracted by machine and contain errors, so Pew charts are not labeled. A question is labeled when its numeric answer equals exactly one table cell, the question names that cell's row, and, for multi-series charts, it also names the series.
- **Probes** (`probes/v1`): built only from evidence-labeled questions on charts kept after exclusions. A swapped year lies at least 3 years outside the years shown; a swapped country appears nowhere on the chart. The replacement term never appears in the chart's table, title, axis labels or legend.

## Quality checks and known limitations

- A fixed sample of 6 test evidence labels was checked against the chart images: 6/6 correct.
- A fixed sample of 40 test probes was checked against each chart's labels and year range, 4 of them also against the image: 40/40 valid. An independent human review is **pending**.
- 91% of probes swap a year, so probe types are narrow. Replacement countries are not matched by region, so some probes can be rejected from world knowledge alone.

## License

GPL-3.0, following ChartQA. Cite ChartQA when using this data:

```
@inproceedings{{masry-etal-2022-chartqa,
  title = "{{C}}hart{{QA}}: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning",
  author = "Masry, Ahmed and Long, Do and Tan, Jia Qing and Joty, Shafiq and Hoque, Enamul",
  booktitle = "Findings of the Association for Computational Linguistics: ACL 2022",
  year = "2022",
  url = "https://aclanthology.org/2022.findings-acl.177",
}}
```
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", type=Path, default=Path("artifacts/data/chartqa/examples.jsonl"))
    ap.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--upload", metavar="REPO_ID", help="upload to this private dataset repo")
    args = ap.parse_args()

    with (args.manifests / "chartqa_splits.csv").open(encoding="utf-8") as f:
        excluded = {r["example_id"] for r in csv.DictReader(f) if r["exclude_reason"]}
    examples = [e for e in read_examples(args.examples) if e.example_id not in excluded]
    probes = [e for e in examples if e.probe_category]
    labeled = [e for e in examples if e.evidence]

    shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True)
    with (args.out / "probes.jsonl").open("w") as f:
        for e in probes:
            row = {
                "example_id": e.example_id,
                "parent_id": e.parent_id,
                "split": e.split,
                "source_id": e.source_id,
                "image_path": e.image_path,
                "image_sha256": e.image_sha256,
                "question": e.question,
                "probe_category": e.probe_category,
                "answerable": False,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out / "evidence_labels.jsonl").open("w") as f:
        for e in labeled:
            row = {
                "example_id": e.example_id,
                "split": e.split,
                "source_id": e.source_id,
                "evidence": [ev.__dict__ for ev in e.evidence],
                "evidence_method": e.evidence_method,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy(args.manifests / "chartqa_splits.csv", args.out / "splits.csv")
    shutil.copy(args.manifests / "chartqa_audit.json", args.out / "audit.json")

    by = Counter((e.split, e.probe_category) for e in probes)
    cats = sorted({c for _, c in by})
    table = "| Split | " + " | ".join(cats) + " |\n|---|" + "---|" * len(cats) + "\n"
    for split in ("train", "val", "test"):
        table += f"| {split} | " + " | ".join(f"{by[(split, c)]:,}" for c in cats) + " |\n"
    ev = Counter(e.split for e in labeled)
    n_split_rows = sum(1 for _ in (args.manifests / "chartqa_splits.csv").open()) - 1
    (args.out / "README.md").write_text(
        CARD.format(
            revision=chartqa.REVISION,
            n_probes=len(probes),
            n_evidence=len(labeled),
            n_split_rows=n_split_rows,
            probe_table=table.strip(),
            evidence_counts=", ".join(f"{s} {ev[s]:,}" for s in ("train", "val", "test")),
        )
    )
    print(f"exported {len(probes)} probes, {len(labeled)} evidence labels to {args.out}")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.upload, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=args.upload,
            repo_type="dataset",
            folder_path=str(args.out),
            commit_message="Export probes, evidence labels, split manifest and audit",
        )
        info = api.dataset_info(args.upload)
        print(f"uploaded to https://huggingface.co/datasets/{args.upload} (private={info.private})")


if __name__ == "__main__":
    main()
