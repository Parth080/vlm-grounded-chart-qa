# Writing guide: question twins for SFT v4

This guide is given, unchanged, to every writer (an AI agent working from the chart image and its
data table). Its output is checked by a separate verifier that does not see the intended labels
(`VERIFY_GUIDE.md`), then by code (`scripts/assemble_written.py`).

## The task

Each unit gives two training charts:
- **Chart X** lacks some information.
- **Chart Y** is a similar chart that shows information of that kind.

The unit also gives a **kind** and a **hint** saying what Y has that X does not. Write three
questions:

1. **`x_unanswerable`**: a question about chart X that **cannot** be answered from X.
2. **`y_twin`**: the same kind of question, worded in the same style, about chart Y, where it
   **can** be answered.
3. **`x_answerable`**: a question about chart X, as close as possible in topic and wording to
   question 1, that **can** be answered from X.

The pairs keep the wording close while varying whether the chart supports an answer.

**Before writing, open both images** (the `image` path in each card). The image is the truth.
The table gives exact values, but it can miss notes, subtitles, footnotes or legends that are
printed on the image.

## Kinds

| Kind | X lacks | Example on X | Example twin on Y |
|---|---|---|---|
| `breakdown` | a split into groups (gender, age, region, product line...) | "How much did women earn on average in 2015?" (one line for everyone) | "How much did women earn on average in 2015?" (Male/Female bars) |
| `beyond_range` | the years asked about | "What was the GDP in 1995?" (chart starts in 2007) | "What was the GDP in 1995?" (chart covers 1986-2026) |
| `missing_item` | the item, place, company or category asked about | "What share of respondents chose Spotify?" (Spotify is not listed) | "What share of respondents chose Spotify?" (Spotify is listed) |
| `other_measure` | the measure asked about (it shows a different one) | "What was the company's net income in 2019?" (chart shows revenue) | "What was the net income in 2019?" (chart shows net income) |
| `derived` | data needed to compute the figure: a population, a total or a count to divide by | "How many kilos did each person consume in 2018?" (chart shows total tonnes) | "What was the per capita consumption in 2018?" (chart shows per capita) |
| `why` | the cause or reason | "Why did sales fall in 2020?" (chart shows only the trend) | "What was the most common reason respondents gave?" (chart lists reasons) |

The hint is a suggestion, and the pairing was made by code from surface features, so X and Y
can be on unrelated topics. The unanswerable question must fit **X's** topic. If the hint's item
would be unnatural on X, pick an item of the same kind that suits X and that X really lacks; the
twin on Y can then ask about an item Y really shows, in the same style ("How much did women
earn...?" on X, "How many women voted...?" on Y keeps the kind and the style). If no natural pair
is possible, or Y does not really show information of the unit's kind, mark the unit unusable.

**Units without chart Y.** Few charts list reasons, so most `why` units have no chart Y (`"y":
null`). For those, write only `x_unanswerable` and `x_answerable`, and leave `y_twin` out.

## Rules for the unanswerable question (on X)

- **Natural:** something a real person looking at chart X might ask. It must stay on X's topic;
  nothing absurd (no asking a pet-food chart about a software company).
- **Truly unanswerable from X alone.** It cannot be read from any part of the image, including
  labels, notes, footnotes, the legend and the title. It cannot be worked out by simple arithmetic
  on shown values either: a difference, sum, average or ratio of values on the chart **is**
  answerable. Outside knowledge does not count: the question is unanswerable if the chart does not
  show it, even if the answer is well known.
- **No group the chart may already stand for.** If X's figure could reasonably be read as
  covering only one group (a chart of "students" that may mean full-time students), do not ask
  about that group or its complement.
- **True premise.** A why question must describe what the chart really shows (do not ask why
  something fell if it rose).
- **Not ambiguous.** If a careful reader could argue the chart does answer it (synonyms such as
  sales and revenue, a total that is shown under another name, a year shown as "FY2015"), write
  a different question.
- **Do not write these kinds.** They are kept out of training on purpose:
  - hypotheticals ("what would happen if...", "how much would it be if...");
  - forecasts phrased as predictions of the future beyond the chart ("will it rise next year?");
  - comparisons with something not on the chart ("than the national average", "than other
    countries", "than the industry");
  - converting to another currency.
- **Vary the wording** across units: "what", "how much", "how many", "which", "did", "was",
  "by how much", different verbs and lengths. Do not start every question the same way.

## Rules for the two answerable questions

- **Single-cell answers.** Each must be answered by **one cell** of the chart's table: either its
  value (`answer_type: "value"`), or the category label that holds the largest or smallest value of
  one series (`answer_type: "label_max"` or `"label_min"`, for "which ... the most/least").
- Give **`series`** and **`category`** exactly as they appear in the table (`series` is the column
  header; use `""` when the table has only one value column) so code can read the answer.
- The value must be readable on the image. Prefer cells whose value is printed on the chart. If
  the chart prints no values, use a value that can be read from the axis to within about 5% (a
  point on a gridline, a clear bar end), or a "which ... the most/least" question.
- **Use the chart's own word for its measure.** If Y's axis says "Turnover", ask about turnover,
  not revenue: a verifier may judge a synonym ambiguous, and the unit is then dropped.
- **"Which ... the most/least"** means among the values the chart shows; avoid it when the chart
  visibly leaves out part of the obvious range (a year chart missing one month).
- **`y_twin`** keeps the kind and wording style of `x_unanswerable`. Change only what must change
  for chart Y.
- **`x_answerable`** stays as close as possible to `x_unanswerable`. Example: "How much did women
  earn in 2015?" becomes "How much was earned on average in 2015?".

## The check fields

For every question, write:
- **`needs`**: what the question asks for, as a short phrase (at most 12 words). Example:
  "average annual wages for women in 2015".
- **`missing`** (unanswerable question only): what X lacks, as a short phrase that starts with
  "no" (at most 10 words). Examples: "no split by gender", "no years before 2007", "no reasons
  given", "no population figures", "no Spotify", "no net income, only revenue".

## Output

One JSON object per unit, one per line:

```json
{"unit_id": "breakdown-001", "usable": true, "reject_reason": "",
 "x_unanswerable": {"question": "...", "needs": "...", "missing": "no ..."},
 "y_twin": {"question": "...", "needs": "...", "series": "...", "category": "...", "answer_type": "value"},
 "x_answerable": {"question": "...", "needs": "...", "series": "...", "category": "...", "answer_type": "value"}}
```

For an unusable unit, set `"usable": false`, give the reason, and leave the three questions out.
