"""Convert the original ChartQA release into canonical `Example` records.

Source layout (from `ChartQA Dataset.zip` in the ahmed-masry/ChartQA dataset repo)::

    <root>/<split>/<split>_human.json       [{"imgname", "query", "label"}, ...]
    <root>/<split>/<split>_augmented.json   machine-generated questions, same fields
    <root>/<split>/png/<imgname>            chart images
    <root>/<split>/tables/<stem>.csv        underlying data tables
    <root>/<split>/annotations/<stem>.json  mark bounding boxes, axis labels, title

The official split is kept as is. Questions from the human and augmented files are kept as
separate slices through `question_source`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path

from groundedqa.images import sha256_file
from groundedqa.schema import SPLITS, Example

DATASET = "chartqa"
REPO_ID = "ahmed-masry/ChartQA"
REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
LICENSE = "GPL-3.0"

# question file suffix -> question_source, ID tag
QUESTION_FILES = {"human": ("human", "h"), "augmented": ("machine", "m")}

# Official ChartQA sizes; conversion fails if the source does not match.
EXPECTED_COUNTS = {
    ("train", "human"): 7398,
    ("train", "machine"): 20901,
    ("val", "human"): 960,
    ("val", "machine"): 960,
    ("test", "human"): 1250,
    ("test", "machine"): 1250,
}


def source_id(imgname: str) -> str:
    return f"{DATASET}:{Path(imgname).stem}"


def iter_examples(
    root: str | Path, revision: str = REVISION, check_counts: bool = True
) -> Iterator[Example]:
    """Yield one `Example` per question, in file order. IDs are stable for a fixed revision."""
    root = Path(root)
    digests: dict[Path, str] = {}
    for split in SPLITS:
        for suffix, (qsource, tag) in QUESTION_FILES.items():
            qfile = root / split / f"{split}_{suffix}.json"
            rows = json.loads(qfile.read_text(encoding="utf-8"))
            expected = EXPECTED_COUNTS.get((split, qsource))
            if check_counts and expected is not None and len(rows) != expected:
                raise ValueError(f"{qfile}: expected {expected} questions, found {len(rows)}")
            for idx, row in enumerate(rows):
                rel_image = Path(split) / "png" / row["imgname"]
                image = root / rel_image
                if image not in digests:
                    if not image.is_file():
                        raise FileNotFoundError(f"{qfile} row {idx}: missing image {image}")
                    digests[image] = sha256_file(image)
                yield Example(
                    example_id=f"{DATASET}-{split}-{tag}-{idx:05d}",
                    dataset=DATASET,
                    dataset_revision=revision,
                    source_id=source_id(row["imgname"]),
                    image_path=rel_image.as_posix(),
                    image_sha256=digests[image],
                    split=split,
                    question=str(row["query"]).strip(),
                    answers=(str(row["label"]).strip(),),
                    answerable=True,
                    question_source=qsource,
                )


def table_path(root: str | Path, split: str, imgname: str) -> Path:
    return Path(root) / split / "tables" / f"{Path(imgname).stem}.csv"


def annotation_path(root: str | Path, split: str, imgname: str) -> Path:
    return Path(root) / split / "annotations" / f"{Path(imgname).stem}.json"


def table_digest(path: str | Path) -> str | None:
    """SHA-256 of a normalized data table: cells stripped and lowercased, blank rows dropped.

    Two charts with the same digest plot the same data, even when their images differ. Returns
    None for tables with no data rows (header only or empty), which carry no identity.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = [
        "|".join(cell.strip().lower() for cell in row)
        for row in csv.reader(io.StringIO(text))
        if any(cell.strip() for cell in row)
    ]
    if len(rows) < 2:
        return None
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def _norm_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def chart_title(path: str | Path) -> str:
    """Normalized chart title from an annotation file; empty when the chart has none."""
    ann = json.loads(Path(path).read_text(encoding="utf-8"))
    title = (ann.get("general_figure_info", {}).get("title") or {}).get("text") or ""
    return _norm_text(title)


def _number(cell: str) -> float | None:
    try:
        x = float(cell.replace(",", "").replace("%", "").strip())
    except ValueError:
        return None
    return None if math.isnan(x) else x


Table = dict[str, dict[str, float | None]]


def read_table(path: str | Path) -> Table:
    """Data cells keyed by normalized row label, then normalized column header.

    Cells are parsed as numbers (None if not numeric). Keying by header makes comparisons immune
    to column order, which differs between some re-extracted copies of the same chart.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    rows = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not rows:
        return {}
    header = [_norm_text(h) or f"col{i}" for i, h in enumerate(rows[0])]
    return {
        _norm_text(r[0]): {header[i]: _number(c) for i, c in enumerate(r) if 0 < i < len(header)}
        for r in rows[1:]
        if r and r[0].strip()
    }


def _same(x: float | None, y: float | None) -> bool:
    return x is not None and y is not None and math.isclose(x, y, abs_tol=1e-9)


def value_agreement(a: Table, b: Table) -> float:
    """Share of equal cells between two tables, matched by row label.

    Columns are matched both by header and by position, and the better score is returned:
    re-extracted copies of one chart can differ in column order or in header text.
    """
    header_hits = header_cells = position_hits = position_cells = 0
    for label in a.keys() | b.keys():
        ra, rb = a.get(label, {}), b.get(label, {})
        columns = ra.keys() | rb.keys()
        header_cells += len(columns)
        header_hits += sum(_same(ra.get(c), rb.get(c)) for c in columns)
        position_cells += max(len(ra), len(rb))
        position_hits += sum(_same(x, y) for x, y in zip(ra.values(), rb.values(), strict=False))
    scores = [
        hits / cells
        for hits, cells in ((header_hits, header_cells), (position_hits, position_cells))
        if cells
    ]
    return max(scores, default=0.0)


def same_title_groups(
    root: str | Path,
    charts: dict[str, tuple[str, str]],
    min_agreement: float = 0.5,
    min_title_words: int = 4,
) -> list[list[str]]:
    """Group charts that share title and row labels and agree on most values.

    Catches the same chart re-rendered, including Pew charts whose machine-extracted tables differ
    between copies. Requiring value agreement keeps apart different surveys published under the
    same title. `charts` maps source_id -> (split, imgname); groups are `<split>:<source_id>`.
    """
    candidates: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    tables: dict[str, Table] = {}
    for sid, (split, imgname) in sorted(charts.items()):
        ann, tab = annotation_path(root, split, imgname), table_path(root, split, imgname)
        if not ann.is_file() or not tab.is_file():
            continue
        title = chart_title(ann)
        tables[sid] = read_table(tab)
        if len(title.split()) < min_title_words or len(tables[sid]) < 2:
            continue
        candidates.setdefault((title, tuple(sorted(tables[sid]))), []).append(sid)

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for members in candidates.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if value_agreement(tables[a], tables[b]) >= min_agreement:
                    parent[find(b)] = find(a)

    groups: dict[str, list[str]] = {}
    for sid in parent:
        groups.setdefault(find(sid), []).append(sid)
    for root_id in list(groups):
        if root_id not in groups[root_id]:
            groups[root_id].append(root_id)
    return sorted(sorted(f"{charts[s][0]}:{s}" for s in g) for g in groups.values() if len(g) > 1)
