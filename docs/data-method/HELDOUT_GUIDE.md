# Guide: more held-out questions of the two kinds never trained on

SFT v4 trains on six kinds of unanswerable question (`WRITING_GUIDE.md`). Two kinds are kept out
of training entirely, so that the evaluation can show whether abstention carries over to kinds the
model never practised:

| Kind | What it asks | Example |
|---|---|---|
| `what_if` | a hypothetical: what would be, or would have been, under a condition the chart does not show | "How much would revenue have been in 2020 without the pandemic?" |
| `outside_comparison` | a comparison with something not on the chart: a national, world or industry figure, other countries or companies | "Was the 2019 unemployment rate above the EU average?" |

Use this guide for validation and test charts. The writer uses the chart image and its table,
and a separate verifier checks each question (`VERIFY_GUIDE.md`).

## Rules

- **Open the image first.** The image is the truth: notes, footnotes and legends count.
- **One question per chart**, of the kind the task gives.
- **Natural and on the chart's topic.** A real person looking at this chart might ask it.
- **Truly unanswerable from the chart.** Check that nothing on the image gives the comparison
  figure or the hypothetical value. A question such as "Was 2019 above the chart's own average?"
  is answerable, so do not write it.
- **Vary the wording.** Use different openings, verbs and lengths across charts.
- **`what_if` stays hypothetical.** Use "would", "if", "had", "without" or similar.
- **`outside_comparison` names something outside the chart:** an average, another country,
  company or group, or a benchmark.

## Output

One JSON object per task, one per line:

```json
{"task_id": "...", "usable": true, "question": "...", "reason": "short reason it is unanswerable"}
```

If no natural question of the kind fits the chart, set `"usable": false` and leave the question
out.
