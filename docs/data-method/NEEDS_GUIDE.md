# Guide: the "needs" text for existing ChartQA questions

In the question-twin experiment every training reply starts with `"needs"`: what the question asks
for. For newly written questions, the writer gives it. For existing ChartQA questions in the training
mix, an AI agent writes it from the question alone, following this guide. The chart is not needed:
`needs` restates the question, it does not answer it.

## Rules

- A short noun phrase, **at most 12 words**, saying what information the question asks for.
- Keep the specific terms the question uses: years, places, groups, series, measures, units.
  These are what get compared with the chart.
- Do not answer the question, judge it, or add anything the question does not say.
- No double quotes and no line breaks.
- For questions about a calculation, name the calculation and its inputs:
  - "What is the difference between the highest and lowest values?" →
    "difference between the highest and lowest values"
  - "What is the average of the last three years?" → "average of the last three years"
- For yes/no questions, name what must be checked:
  - "Is the value in 2015 greater than in 2010?" → "whether the 2015 value exceeds the 2010 value"
- For questions about colours, positions or counts of marks, say so:
  - "How many bars are there?" → "number of bars"
  - "What colour is the largest segment?" → "colour of the largest segment"

## Illustrative examples

| Question | needs |
|---|---|
| What was the median household income in North District in 2019? | median household income in North District in 2019 |
| What share of annual sales came from bicycles in 2020? | share of annual sales from bicycles in 2020 |
| What was the value for Store East? | value for Store East |
| Which country has the highest value? | country with the highest value |
| What is the sum of the two smallest segments? | sum of the two smallest segments |

## Output

One JSON object per question, one per line, in the order given:

```json
{"example_id": "...", "needs": "..."}
```
