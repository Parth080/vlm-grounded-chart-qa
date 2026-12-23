"""Pick chart pairs for the written question twins (SFT v4 training data).

    uv run python scripts/build_written_tasks.py --out artifacts/written/tasks.jsonl

Each task is one unit of the written data: a chart X that lacks some information and a similar
chart Y that shows it. Writers then ask the same kind of question of both charts (unanswerable on
X, answerable on Y) and a close answerable question on X. Kinds, with what pairs X and Y:

    breakdown       Y splits its measure into groups (series); X has one series and a similar
                    measure ("women's earnings" on a chart of everyone's earnings)
    beyond_range    both have years; Y shows years at least two years outside X's range
    missing_item    both have label categories; Y shows an item that appears nowhere on X
    other_measure   same kind of categories; Y has a different measure in the same unit
                    ("net income" asked of a revenue chart)
    derived         Y shows a rate, a per-person figure or a share; X shows the plain amount, so
                    the question needs data X lacks (population, a total)
    why             Y lists reasons people gave; X shows a trend whose cause it does not show

Only training charts are used, each chart at most once. Y comes from publishers whose tables are
exact (Statista, OWID, OECD), because twin answers are read from the table. Also writes a card for
every chart in the tasks: its measure, categories, series and table, and the path of its image.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from groundedqa.data import chartqa, charts, evidence, probes

KINDS = {
    "breakdown": 170,
    "missing_item": 120,
    "beyond_range": 90,
    "other_measure": 130,
    "derived": 130,
    "why": 60,
}
WHY_SOLO = 45
SEED = 0
GROUP_SERIES = re.compile(
    r"\b(male|female|men|women|boys|girls|urban|rural|age|aged|years|under|over|and older|"
    r"white|black|hispanic|asian|rich|poor|income|educat|graduate|college|school|married|single|"
    r"full.time|part.time|employ|north|south|east|west|region|online|offline|domestic|foreign|"
    r"import|export|public|private|total)\b|\d+\s*(-|to|–)\s*\d+",
    re.IGNORECASE,
)
RATE = re.compile(
    r"\b(shr|per (capita|inhabitant|resident|person|head|employee|household|1,?000|10,?000|"
    r"100,?000|million)|rate|share|percentage|percent)\b",
    re.IGNORECASE,
)
FAMILIES = (
    {"revenue", "revenues", "sales", "income", "profit", "profits", "earnings", "ebitda", "ebit",
     "assets", "spending", "expenditure", "expenditures", "costs", "turnover", "investment",
     "investments", "debt", "capitalization", "budget", "exports", "imports", "dividends"},
    {"users", "subscribers", "visitors", "employees", "customers", "members", "students",
     "passengers", "viewers", "players", "tourists", "arrivals", "deaths", "cases", "births",
     "patients", "households", "stores", "units", "shipments", "downloads"},
)  # fmt: skip
# Words that often name the same measure; an other_measure pair never crosses within a group.
SYNONYMS = (
    {"sales", "revenue", "revenues", "turnover"},
    {"spending", "expenditure", "expenditures", "costs", "budget"},
    {"income", "earnings", "profit", "profits", "ebit", "ebitda"},
    {"customers", "users", "subscribers", "members", "viewers", "players", "visitors"},
    {"tourists", "arrivals", "passengers", "visitors"},
)


def _same_measure(a: set, b: set) -> bool:
    return any(a & g and b & g for g in SYNONYMS)


REASON = re.compile(r"\b(reasons?|because|why|causes?|motivations?)\b", re.IGNORECASE)
UNIT_WORDS = {
    "million", "billion", "thousand", "u", "s", "dollars", "euros", "pounds", "gbp", "usd",
    "eur", "yuan", "yen", "rupees", "number", "share", "percentage", "in", "of", "metric", "tons",
}  # fmt: skip


def card(root: Path, split: str, source_id: str) -> dict:
    name = source_id.split(":", 1)[1] + ".png"
    header, rows = evidence.read_raw_table(chartqa.table_path(root, split, name))
    ann = probes.load_annotation(chartqa.annotation_path(root, split, name))
    family = evidence.chart_family(source_id)
    cats = charts.category_labels(rows, ann, family)
    series = charts.series_labels(header, ann, family)
    title = ((charts._general(ann).get("title") or {}) or {}).get("text") or ""
    return {
        "source_id": source_id,
        "split": split,
        "family": family,
        "image": str((root / split / "png" / name).resolve()),
        "title": title.strip(),
        "measure": charts.measure_label(header, ann, family),
        "summary": charts.describe(header, rows, ann, family),
        "categories": cats,
        "series": series if len(series) > 1 else [],
        "year_axis": charts.is_year_axis(cats),
        "table": [header, *rows[:40]],
        "table_rows": len(rows),
        "words": probes.chart_words(header, rows, ann),
    }


def years(c: dict) -> set[int]:
    return {y for x in c["categories"] if (y := charts._year(x)) is not None}


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in charts._STOP}


def pairs_for(kind: str, cards: list[dict], rng: random.Random) -> list[tuple[dict, dict, str]]:
    """Candidate (X, Y, hint) pairs for one kind, most similar first within each Y."""
    mw = {c["source_id"]: charts.measure_words(c["measure"]) for c in cards}
    index: dict[str, list[dict]] = defaultdict(list)
    for c in cards:
        for w in mw[c["source_id"]] - UNIT_WORDS:
            index[w].append(c)
    trusted = [c for c in cards if c["family"] in evidence.TRUSTED_FAMILIES and c["measure"]]
    out = []
    for y in rng.sample(trusted, len(trusted)):
        ym = mw[y["source_id"]]
        if kind == "other_measure":  # same unit, a different measure of the same family
            yh = ym - UNIT_WORDS
            fam = next((f for f in FAMILIES if yh & f), None)
            cands = {
                x["source_id"]: x
                for w in (fam or set()) - yh
                for x in index[w]
                if not (mw[x["source_id"]] - UNIT_WORDS) & yh
                and not _same_measure(mw[x["source_id"]] - UNIT_WORDS, yh)
            }
        else:
            cands = {x["source_id"]: x for w in ym - UNIT_WORDS for x in index[w]}
        cands.pop(y["source_id"], None)
        best = None
        for x in cands.values():
            xm = mw[x["source_id"]]
            sim = charts._jaccard(xm, ym)
            hint = None
            if kind == "breakdown":
                groups = [s for s in y["series"] if GROUP_SERIES.search(s)]
                if len(groups) >= 2 and not x["series"] and sim >= 0.5:
                    absent = [g for g in groups if charts._words(g) not in x["words"]]
                    if len(absent) == len(groups):
                        hint = f"Y splits by: {', '.join(y['series'])}"
            elif kind == "beyond_range":
                yx, yy = years(x), years(y)
                if x["year_axis"] and y["year_axis"] and yx and sim >= 0.6 and not x["series"]:
                    outside = sorted(v for v in yy if v <= min(yx) - 2 or v >= max(yx) + 2)
                    if outside and not any(str(v) in x["words"] for v in outside):
                        hint = f"years on Y but not X: {', '.join(map(str, outside[:6]))}"
            elif kind == "missing_item":
                if not x["year_axis"] and not y["year_axis"] and sim >= 0.5:
                    absent = [
                        cat
                        for cat in y["categories"]
                        if content_words(cat)
                        and not any(f" {w} " in x["words"] for w in content_words(cat))
                    ]
                    if absent:
                        hint = f"items on Y but nowhere on X: {', '.join(absent[:6])}"
            elif kind == "other_measure":
                xu, yu = xm & UNIT_WORDS, ym & UNIT_WORDS
                xh, yh = xm - UNIT_WORDS, ym - UNIT_WORDS
                if (
                    x["year_axis"] == y["year_axis"]
                    and xu
                    and xu == yu
                    and xh
                    and yh
                    and not xh & yh
                    and not x["series"]
                ):
                    hint = f"X measures: {x['measure']}; Y measures: {y['measure']}"
            elif kind == "derived":
                if RATE.search(y["measure"]) and not RATE.search(x["measure"]):
                    core_y = content_words(RATE.sub(" ", y["measure"])) - UNIT_WORDS
                    core_x = content_words(x["measure"]) - UNIT_WORDS
                    if core_y and core_x and len(core_x & core_y) / len(core_x | core_y) >= 0.4:
                        hint = f"Y shows a rate or share: {y['measure']}; X shows: {x['measure']}"
            if hint and (best is None or sim > best[0]):
                best = (sim, x, hint)
        if kind == "why" and REASON.search(" ".join([y["measure"], y["title"], *y["categories"]])):
            trend = [c for c in cards if c["year_axis"] and len(c["categories"]) >= 5]
            x = rng.choice(trend)
            best = (0.0, x, "Y lists reasons people gave; X shows a trend over time")
        if best:
            out.append((best[1], y, best[2]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/raw/chartqa/ChartQA Dataset"),
        help="unpacked ChartQA release, for the chart images and tables",
    )
    ap.add_argument(
        "--summaries",
        type=Path,
        default=Path("data/charts/chart_summaries.jsonl"),
        help="chart descriptions used to pair a chart with a similar one",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/written/tasks.jsonl"),
        help="where to write the writing tasks, one chart pair each",
    )
    ap.add_argument(
        "--cards",
        type=Path,
        default=Path("artifacts/written/cards.jsonl"),
        help="where to write the per-task chart cards shown to the writer",
    )
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.summaries.open(encoding="utf-8")]
    cards = [card(args.root, r["split"], r["source_id"]) for r in rows if r["split"] == "train"]
    rng = random.Random(SEED)
    used: set[str] = set()
    tasks = []
    for kind, n in KINDS.items():
        got = 0
        for x, y, hint in pairs_for(kind, cards, random.Random(f"{SEED}-{kind}")):
            if got == n:
                break
            if x["source_id"] in used or y["source_id"] in used:
                continue
            used |= {x["source_id"], y["source_id"]}
            got += 1
            tasks.append({"unit_id": f"{kind}-{got:03d}", "kind": kind, "x": x["source_id"],
                          "y": y["source_id"], "hint": hint})  # fmt: skip
        print(f"{kind}: {got}/{n}")
    # Few training charts list reasons, so most why units have no twin chart: the writer gives
    # the unanswerable question and the close answerable one on X only.
    trend = sorted(
        (c for c in cards if c["year_axis"] and len(c["categories"]) >= 5 and c["measure"]),
        key=lambda c: c["source_id"],
    )
    solo_rng = random.Random(f"{SEED}-why-solo")
    got = 0
    for x in solo_rng.sample(trend, len(trend)):
        if got == WHY_SOLO:
            break
        if x["source_id"] in used:
            continue
        used.add(x["source_id"])
        got += 1
        hint = "no twin chart: write x_unanswerable and x_answerable"
        tasks.append({"unit_id": f"why-solo-{got:03d}", "kind": "why", "x": x["source_id"],
                      "y": None, "hint": hint})  # fmt: skip
    print(f"why (no twin chart): {got}/{WHY_SOLO}")
    rng.shuffle(tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    by_id = {c["source_id"]: c for c in cards}
    with args.cards.open("w", encoding="utf-8") as f:
        for sid in sorted(used):
            c = {k: v for k, v in by_id[sid].items() if k != "words"}
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(tasks)} tasks, {len(used)} charts -> {args.out}")


if __name__ == "__main__":
    main()
