# Verification guide: blind check of the written questions

This guide is given, unchanged, to every verifier: an AI agent that did not write the questions
and does not see the labels the writer intended. Each item is one question and one chart. The
writer's labels and the verifier's verdicts are compared by code (`scripts/assemble_written.py`);
any disagreement drops the item and its twin unit.

## The task

For each item, open the chart image at the `image` path, look at the data table
in the card, and decide whether **the question can be answered from this chart alone**.

**Answerable** means the answer can be read from the image, or worked out from values shown on it
by simple arithmetic (a difference, sum, average, ratio or ranking of shown values). Everything
printed on the image counts: labels, notes, footnotes, the legend and the title.

**Unanswerable** means the chart does not show what is needed, for example:
- a group split it does not have;
- a year it does not cover;
- an item it does not list;
- a different measure;
- data from elsewhere, such as population or a total;
- a cause or reason.

Outside knowledge does not count: if the chart does not show it, it is unanswerable, even if the
answer is well known.

## What to report for each item

- **`answerable`**: true or false.
- If answerable:
  - **`answer`**: the answer as a short string, exactly as the chart prints it (for a label,
    the category name).
  - **`series`** and **`category`**: the one table cell it comes from, copied exactly from the
    table (`series` is the column header; `""` when the table has one value column). Leave them
    empty if no single cell gives the answer.
  - Write numbers without thousands separators or spaces ("1514823", not "1 514 823").
  - For a "which ... the most/least" question, the answer is the category name, and `series` and
    `category` are the cell that holds the winning value. "Most" and "least" mean among the
    values the chart shows.
- **`ambiguous`**: true if a careful reader could reasonably argue either way. Examples: synonyms
  such as sales and revenue; a value shown under another name; a fiscal year against a calendar
  year; a vague question.
- **`natural`**: false only if no real person looking at this chart would ask it: garbled,
  absurd, or about a wholly unrelated subject. A question about a related measure, group, year or
  item the chart lacks is natural (and unanswerable).
- **`description_ok`**: each item also gives `description`, a one-line description of the chart
  made by code from its annotation. True if its measure and unit, its categories or years and its
  series (when listed) agree with what the image shows; false if any part is wrong (for example
  the image's axis names a different measure). The description may shorten lists with "...".
- **`note`**: one short sentence explaining the decision when it is not obvious.

Judge each item on its own; items are shuffled and unrelated. Do not try to guess what the writer
intended.

## Output

One JSON object per item, one per line:

```json
{"item_id": "...", "answerable": false, "answer": "", "series": "", "category": "", "ambiguous": false, "natural": true, "description_ok": true, "note": ""}
```
