"""Inspect answers, evidence and refusals from a saved run in a browser or as JSON."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from html import escape
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

from groundedqa.schema import Prediction, read_examples


def render_case(case: dict, output: Path, index: int) -> str:
    prediction = case["prediction"]
    image = escape(quote(relpath(case["image"], output.parent)))
    expected = ", ".join(case["expected"]) or "Not shown"
    decision = "Not shown" if prediction["abstain"] else prediction["answer"] or "No parsed answer"
    evidence = [
        " · ".join(piece for piece in item.values() if piece) for item in prediction["evidence"]
    ]
    hidden = " hidden" if index else ""
    fields = [
        ("Expected", expected),
        ("Model answer", decision),
        ("Refused", "Yes" if prediction["abstain"] else "No"),
        ("Evidence", " / ".join(evidence) or "None"),
        ("Batch generation time", f"{case['batch_seconds']:.3f} s for {case['batch_size']}"),
    ]
    content = "".join(f"<dt>{name}</dt><dd>{escape(value)}</dd>" for name, value in fields)
    return (
        f'<article id="case-{index}"{hidden}><h2>{escape(case["question"])}</h2>'
        f'<div class="result"><img src="{image}" loading="lazy" alt="Chart for this question">'
        f"<div><dl>{content}</dl><details><summary>Raw model reply</summary>"
        f"<pre>{escape(prediction['raw_text'])}</pre></details></div></div></article>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run",
        type=Path,
        required=True,
        help="run directory to inspect, from artifacts/runs/",
    )
    ap.add_argument(
        "--examples",
        type=Path,
        default=Path("artifacts/data/chartqa/examples.jsonl"),
        help="canonical records, to show each question next to its prediction",
    )
    ap.add_argument(
        "--images",
        type=Path,
        default=Path("artifacts/raw/chartqa/ChartQA Dataset"),
        help="unpacked ChartQA release, to resolve each chart image path",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example-id", help="print a single case as JSON")
    mode.add_argument("--html", type=Path, help="write an interactive local case viewer")
    args = ap.parse_args()

    with (args.run / "predictions.jsonl").open() as f:
        predictions = {
            p.example_id: p for p in (Prediction.from_dict(json.loads(line)) for line in f)
        }
    with (args.run / "generations.jsonl").open() as f:
        timings = {g["example_id"]: g for g in map(json.loads, f)}
    examples = {
        e.example_id: e for e in read_examples(args.examples) if e.example_id in predictions
    }
    if args.example_id:
        ids = [args.example_id]
    else:
        with (args.run / "scores.jsonl").open() as f:
            scores = list(map(json.loads, f))
        groups = (
            [s for s in scores if s["correct_reference"]],
            [s for s in scores if not s["answerable"] and s["abstained"]],
            [s for s in scores if not s["answerable"] and s["answered"]],
            [s for s in scores if s["answerable"] and s["abstained"]],
        )
        ids = list(dict.fromkeys(s["example_id"] for group in groups for s in group[:3]))
        if not ids:
            ids = list(predictions)[:4]
    if not ids:
        ap.error("the run has no predictions")

    cases = []
    for ex_id in ids:
        if ex_id not in examples or ex_id not in timings:
            ap.error(f"example or generation missing for {ex_id}")
        ex = examples[ex_id]
        image = args.images / ex.image_path
        if not image.is_file():
            ap.error(f"chart image missing at {image}")
        cases.append(
            {
                "example_id": ex_id,
                "image": str(image),
                "question": ex.question,
                "expected": ex.answers,
                "prediction": asdict(predictions[ex_id]),
                "batch_seconds": timings[ex_id]["batch_seconds"],
                "batch_size": timings[ex_id]["batch_size"],
            }
        )
    if args.example_id:
        print(json.dumps(cases[0], indent=2, ensure_ascii=False))
        return

    options = "".join(
        f'<option value="{i}">{escape(case["question"])}</option>' for i, case in enumerate(cases)
    )
    articles = "\n".join(render_case(case, args.html, i) for i, case in enumerate(cases))
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.html.write_text(
        f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Grounded chart QA</title><style>
body {{max-width: 70rem; margin: 2rem auto; padding: 0 1rem; color: #192631;
background: #f5f7f8; font: 1rem/1.5 system-ui}}
select {{max-width: 100%; font: inherit; margin: 0 0 1rem .5rem}}
article {{background: white; border: 1px solid #cdd6dc; padding: 1.2rem; border-radius: .5rem}}
.result {{display: grid; grid-template-columns: repeat(auto-fit,minmax(min(24rem,100%),1fr));
gap: 1.5rem; align-items: start}}
img {{width: 100%; max-height: 34rem; object-fit: contain}}
dl {{display: grid; grid-template-columns: max-content 1fr; gap: .5rem 1rem}}
dt {{font-weight: 650}} dd {{margin: 0}} pre {{white-space: pre-wrap; overflow-wrap: anywhere}}
</style><main><h1>Grounded chart QA</h1>
<label for="case">Question</label><select id="case">{options}</select>
{articles}</main><script>
const selector = document.querySelector('#case');
selector.addEventListener('change', () => {{
  for (const article of document.querySelectorAll('article')) {{
    article.hidden = article.id !== `case-${{selector.value}}`;
  }}
}});
</script></html>\n""",
        encoding="utf-8",
    )
    print(args.html)


if __name__ == "__main__":
    main()
