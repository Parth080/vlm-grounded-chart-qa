# Grounded Chart QA with a Compact Vision-Language Model

Fine-tuning a small vision-language model to answer questions about charts, cite the value it read, and say "not shown" when the chart does not contain the answer, then measuring what it costs to serve.

**Status:** in progress. No results yet.

## What this project measures

- **Accuracy** on ChartQA (relaxed accuracy).
- **Evidence:** whether the cited series, category and value match the chart.
- **Hallucination rate** on paired questions about things that are not in the chart.
- **False-refusal rate** on questions that are answerable.
- **Serving cost:** quality vs. latency vs. GPU memory across image resolutions.

## Approach

1. Baseline evaluation and failure analysis of the base model.
2. QLoRA supervised fine-tuning on grounded answers and valid abstentions.
3. DPO preferring evidence-backed answers over plausible misreads and fabricated evidence.
4. Base vs. SFT vs. SFT+DPO on identical held-out examples.
5. Image-resolution sweep and multimodal serving benchmarks.

All training and evaluation targets a single 16 GB T4 GPU.

Results, commands and model links will be added here as runs complete.
