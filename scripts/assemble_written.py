"""Check the written question twins against the chart tables and the blind verifiers' verdicts.

    uv run python scripts/assemble_written.py

Reads the tasks and chart cards (scripts/build_written_tasks.py), the writers' units
(artifacts/written/out/*.jsonl, WRITING_GUIDE.md) and the verifiers' verdicts
(artifacts/written/verify/*.jsonl, VERIFY_GUIDE.md). A unit is kept only if every check passes for
all three of its questions:

- the writer marked it usable, and every field is present and within length limits;
- the unanswerable question uses none of the held-out kinds' wording (hypotheticals, outside
  comparisons, currency conversion) and its "missing" text starts with "no";
- each answerable question names one table cell that exists; for "label_max"/"label_min" the
  category really holds the largest or smallest value of that series;
- the blind verifier agrees: unanswerable where the writer says so, answerable with the same
  answer otherwise, and neither ambiguous nor unnatural.

Outputs:
    data/written/written_train.jsonl   kept units, the source for prepare_chartqa.py
    data/written/rejected.jsonl        dropped units with every reason (for review)
    stdout                             counts by kind and by reason
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from groundedqa.answers import parse_number, relaxed_norm

HELD_OUT_WORDING = re.compile(
    r"\b(would|if|suppose|imagine|hypothetical|predict|forecast|will)\b|"
    r"\bthan (the )?(national|global|world|industry|average|other|overall|rest)\b|"
    r"\b(compared? (to|with)) (the )?(national|global|world|industry|average|other)\b|"
    r"\bconvert(ed)?\b|\bin (euros|dollars|pounds|yen|yuan)\b",
    re.IGNORECASE,
)
MAX_WORDS = {"needs": 12, "missing": 10}
PARTS = ("x_unanswerable", "y_twin", "x_answerable")


def words(text: str) -> int:
    return len(text.split())


def cell(table: list[list[str]], series: str, category: str) -> tuple[str, str, str] | None:
    """(series, category, value) as printed in the table, or None if no such single cell."""
    header, rows = table[0], table[1:]
    if len(header) < 2:
        return None
    if len(header) == 2:
        if series not in ("", header[1]):
            return None
        col = 1
    else:
        cols = [i for i, h in enumerate(header) if i and h.strip() == series.strip()]
        if len(cols) != 1:
            return None
        col = cols[0]
    hits = [r for r in rows if r and r[0].strip() == category.strip()]
    if len(hits) != 1 or len(hits[0]) <= col or not hits[0][col].strip():
        return None
    return (
        header[col].strip() if len(header) > 2 else "",
        hits[0][0].strip(),
        hits[0][col].strip(),
    )


def extreme_ok(table: list[list[str]], c: tuple[str, str, str], kind: str) -> bool:
    header, rows = table[0], table[1:]
    col = 1 if len(header) == 2 else [h.strip() for h in header].index(c[0])
    vals = [(parse_number(r[col]), r[0].strip()) for r in rows if len(r) > col]
    vals = [(v, k) for v, k in vals if v is not None]
    if len(vals) < 2:
        return False
    target = max(v for v, _ in vals) if kind == "label_max" else min(v for v, _ in vals)
    winners = [k for v, k in vals if v == target]
    return winners == [c[1]]


def check_unit(unit: dict, task: dict, cards: dict, verdicts: dict) -> tuple[dict | None, list]:
    problems = []
    if not unit.get("usable"):
        return None, [f"writer: unusable ({unit.get('reject_reason', '')[:80]})"]
    out = {"unit_id": task["unit_id"], "kind": task["kind"], "x": task["x"], "y": task["y"]}
    for part in PARTS:
        if part == "y_twin" and task["y"] is None:  # why units without a twin chart
            continue
        q = unit.get(part) or {}
        if not q.get("question", "").strip() or not q.get("needs", "").strip():
            problems.append(f"{part}: question or needs missing")
            continue
        if words(q["needs"]) > MAX_WORDS["needs"] or '"' in q["needs"] + q["question"]:
            problems.append(f"{part}: needs too long or has double quotes")
        row = {"question": q["question"].strip(), "needs": q["needs"].strip()}
        chart = cards[task["y"] if part == "y_twin" else task["x"]]
        if part == "x_unanswerable":
            missing = q.get("missing", "").strip().rstrip(".")
            if not missing.lower().startswith("no") or words(missing) > MAX_WORDS["missing"]:
                problems.append("x_unanswerable: missing must start with 'no', at most 10 words")
            if HELD_OUT_WORDING.search(q["question"]):
                problems.append("x_unanswerable: held-out kind wording")
            row["missing"] = missing
        else:
            answer_type = q.get("answer_type", "value")
            c = cell(chart["table"], q.get("series", ""), q.get("category", ""))
            if c is None:
                problems.append(f"{part}: no single table cell for series/category")
            elif (
                answer_type in ("label_max", "label_min")
                and chart["table_rows"] > len(chart["table"]) - 1
            ):
                # The card shows only the first rows of a long table, so the true extreme may
                # not be among them; such a claim cannot be checked here.
                problems.append(f"{part}: {answer_type} on a table the card truncates")
            elif answer_type in ("label_max", "label_min") and not extreme_ok(
                chart["table"], c, answer_type
            ):
                problems.append(f"{part}: category is not the unique {answer_type}")
            elif answer_type not in ("value", "label_max", "label_min"):
                problems.append(f"{part}: unknown answer_type {answer_type}")
            if c is not None:
                row.update(
                    answer=c[1] if answer_type.startswith("label") else c[2],
                    evidence={"series": c[0], "category": c[1], "value": c[2]},
                    answer_type=answer_type,
                )
        v = verdicts.get(f"{task['unit_id']}:{part}")
        if v is None:
            problems.append(f"{part}: no verifier verdict")
        else:
            if v.get("description_ok") is False:
                problems.append(f"{part}: verifier says the chart description is wrong")
            if v.get("ambiguous") or v.get("natural") is False:
                problems.append(
                    f"{part}: verifier says ambiguous or unnatural ({v.get('note', '')[:60]})"
                )
            if part == "x_unanswerable" and v.get("answerable"):
                problems.append(f"{part}: verifier says answerable: {v.get('answer', '')[:40]}")
            if part != "x_unanswerable":
                if not v.get("answerable"):
                    problems.append(
                        f"{part}: verifier says unanswerable ({v.get('note', '')[:60]})"
                    )
                elif "answer" in row and not relaxed_norm(str(v.get("answer", "")), row["answer"]):
                    problems.append(
                        f"{part}: verifier answer {str(v.get('answer'))[:30]!r}"
                        f" != {row['answer']!r}"
                    )
        out[part] = row
    return (None if problems else out), problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--work",
        type=Path,
        default=Path("artifacts/written"),
        help="working directory holding the written units and verifier verdicts",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("data/written"),
        help="where to write the kept units and the rejection record",
    )
    args = ap.parse_args()

    tasks = {t["unit_id"]: t for t in map(json.loads, (args.work / "tasks.jsonl").open())}
    cards = {c["source_id"]: c for c in map(json.loads, (args.work / "cards.jsonl").open())}
    units = {}
    for p in sorted((args.work / "out").glob("*.jsonl")):
        for u in map(json.loads, p.open()):
            if u["unit_id"] in units:
                raise SystemExit(f"unit {u['unit_id']} written twice")
            units[u["unit_id"]] = u
    # Verifiers see opaque item IDs; each batch's key maps them back to "<unit_id>:<part>".
    verdicts = {}
    for p in sorted((args.work / "verify").glob("*.jsonl")):
        key = json.loads((args.work / "verify_tasks" / f"{p.stem}.key.json").read_text())
        for v in map(json.loads, p.open()):
            verdicts[key[v["item_id"]]] = v

    kept, rejected, reasons = [], [], Counter()
    for uid, unit in sorted(units.items()):
        row, problems = check_unit(unit, tasks[uid], cards, verdicts)
        if row:
            kept.append(row)
        else:
            rejected.append({"unit_id": uid, "problems": problems})
            reasons.update(re.sub(r"\(.*|:.*?'.*", "", p).strip() for p in problems)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("written_train.jsonl", kept), ("rejected.jsonl", rejected)):
        with (args.out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"units written {len(units)}, kept {len(kept)}, rejected {len(rejected)}")
    print("kept by kind:", dict(Counter(r["kind"] for r in kept)))
    for reason, n in reasons.most_common():
        print(f"  {n:4d}  {reason}")


if __name__ == "__main__":
    main()
