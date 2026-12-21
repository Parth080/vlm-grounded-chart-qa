"""Export the data this project creates (labels, probes, splits, audit) for the Hugging Face repo.

ChartQA images and original questions are not exported: they are public from the dataset
authors, and every exported record joins to them by ID.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from groundedqa.data import chartqa
from groundedqa.schema import read_examples

DATA_CARD = """
# Data: ChartQA grounding additions

Additions to [ChartQA](https://github.com/vis-nlp/ChartQA) (Masry et al., 2022) for testing whether
a vision-language model answers from the chart, cites what it read, and declines when the chart
does not contain the answer. Built by this project; the code that builds it is in the
[GitHub repository](https://github.com/Parth080/vlm-grounded-chart-qa).

ChartQA images and original questions are **not** included. Records carry IDs, image paths and
image SHA-256 digests that join to the original release, `ChartQA Dataset.zip` in
[`ahmed-masry/ChartQA`](https://huggingface.co/datasets/ahmed-masry/ChartQA) at revision
`{revision}`. An ID such as `chartqa-test-h-00042` means split `test`, the human-written question
file (`m` = machine-generated), row 42 in file order.

## Files

| File | Rows | Contents |
|---|---|---|
| `probes.jsonl` | {n_probes:,} | Unanswerable questions made by changing one thing an answerable lookup question asks for (year, country, time granularity, measure or currency) to something absent from the chart. `parent_id` is the answerable original. |
| `evidence_labels.jsonl` | {n_evidence:,} | The single table cell (series, category, value) a lookup question's answer is read from. |
| `splits.csv` | {n_split_rows:,} | Every question and probe: split, chart ID, publisher, whether it has an evidence label, and a leakage exclusion reason if any. |
| `audit.json` | | Leakage audit details and all counts. |
| `charts/chart_summaries.jsonl` | 20,859 | What each kept chart visibly shows (measure or title, categories, series); `prompt/v4` replies start with it. |
| `heldout/varied_unanswerable_{{val,test}}.jsonl` | 36 / 96 | Varied unanswerable questions written for single charts, with their kind and why the chart cannot answer them; never used for training. |
| `eval/val_probe_like_wording_ids.txt` | 382 | Real validation questions worded like probes (a month, an unusual year or a measure word), to measure refusals on wording alone. |
| `dpo/pool_ids.txt`, `dpo/pool.json` | 1,750 | DPO pool: training questions the SFT adapter was not trained on. |
| `dpo/pairs.jsonl`, `dpo/pairs_summary.json` | see summary | DPO preference pairs (chosen and rejected reply) built from the SFT adapter's replies to the pool; pair kinds are described in the code (`groundedqa.dpo`). |

## Counts

Probes by split and type:

{probe_table}

Evidence labels by split: {evidence_counts}.

## How the data was made

- **Leakage:** the official ChartQA splits contain the same chart in more than one split under different file names. Checks on image bytes, data tables, and title plus table values found 23 such charts. Copies in train/val are excluded (`exclude_reason`), and the official test split is unchanged.
- **Evidence labels** (`single_cell_lookup/v1`): only for Statista, Our World in Data and OECD charts, whose tables are the original data. Pew tables were extracted by machine and contain errors, so Pew charts are not labeled. A question is labeled when its numeric answer equals exactly one table cell, the question names that cell's row, and, for multi-series charts, it also names the series.
- **Probes** (`probes/v4`): built only from evidence-labeled questions on charts kept after exclusions, by changing one thing the question asks for: the year (to one at least 3 years outside the chart), the country, the time granularity (a month, quarter or half of a year on a yearly chart), the measure (to a sibling such as net income for revenue), or the currency (to one the chart does not use). The replacement never appears in the chart's table, title, axis labels or legend. Currency probes exist only in validation and test and are never trained on, to test generalization. Every validation and test measure and currency probe was reviewed by hand (`reviews/`). **Chart swaps** keep a real question word for word and pair it with a look-alike chart (same publisher, similar measure label) that does not show the category the answer is read from. **Varied written questions** (`varied_heldout`, validation and test only) were written for single charts by Claude and checked against each chart's table and, where needed, its image; a review by a person is pending.

## Quality checks and known limitations

- A fixed sample of 6 test evidence labels was checked against the chart images: 6/6 correct (`../reviews/evidence_labels_test_sample6.jsonl`).
- A fixed sample of 40 test probes was checked against each chart's labels and year range, 4 of them also against the image: 40/40 valid (`../reviews/probes_test_sample40_first_pass.jsonl`). An independent human review is **pending**.
- Replacement countries are not matched by region, so some country probes can be rejected from world knowledge alone. Granularity probes about stock quantities (e.g. population in a given month) are the least clear-cut, and a few that name the end of a year ("by the end of December 2021") can mean the yearly value the chart shows.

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


def export_data(examples_path: Path, manifests: Path, out: Path) -> dict:
    """Write probes, evidence labels, split manifest, audit and a data card into `out`."""
    with (manifests / "chartqa_splits.csv").open(encoding="utf-8") as f:
        excluded = {r["example_id"] for r in csv.DictReader(f) if r["exclude_reason"]}
    examples = [e for e in read_examples(examples_path) if e.example_id not in excluded]
    probes = [e for e in examples if e.probe_category]
    labeled = [e for e in examples if e.evidence]

    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with (out / "probes.jsonl").open("w") as f:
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
    with (out / "evidence_labels.jsonl").open("w") as f:
        for e in labeled:
            row = {
                "example_id": e.example_id,
                "split": e.split,
                "source_id": e.source_id,
                "evidence": [ev.__dict__ for ev in e.evidence],
                "evidence_method": e.evidence_method,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy(manifests / "chartqa_splits.csv", out / "splits.csv")
    shutil.copy(manifests / "chartqa_audit.json", out / "audit.json")
    external_manifest = manifests / "chartqapro_splits.csv"
    if external_manifest.is_file():
        (out / "manifests").mkdir()
        shutil.copy(external_manifest, out / "manifests" / external_manifest.name)

    by = Counter((e.split, e.probe_category) for e in probes)
    cats = sorted({c for _, c in by})
    table = "| Split | " + " | ".join(cats) + " |\n|---|" + "---|" * len(cats) + "\n"
    for split in ("train", "val", "test"):
        table += f"| {split} | " + " | ".join(f"{by[(split, c)]:,}" for c in cats) + " |\n"
    ev = Counter(e.split for e in labeled)
    n_split_rows = sum(1 for _ in (manifests / "chartqa_splits.csv").open()) - 1
    (out / "README.md").write_text(
        DATA_CARD.format(
            revision=chartqa.REVISION,
            n_probes=len(probes),
            n_evidence=len(labeled),
            n_split_rows=n_split_rows,
            probe_table=table.strip(),
            evidence_counts=", ".join(f"{s} {ev[s]:,}" for s in ("train", "val", "test")),
        )
    )
    return {"probes": len(probes), "evidence_labels": len(labeled), "split_rows": n_split_rows}
