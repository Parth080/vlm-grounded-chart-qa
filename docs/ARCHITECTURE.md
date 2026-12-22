# Architecture

Grounded Chart QA evaluates what a vision-language model can answer from an uploaded chart and when it abstains. Each answer can include the chart values the model cites.

## Data and splits

[ChartQA preparation](../scripts/prepare_chartqa.py) converts the upstream chart release into canonical question records. It uses chart IDs, image digests, and normalized tables to detect cross-split duplicates. Perceptual hashes flag candidates for review. The official test split takes priority when a duplicate is confirmed.

A record identifies the chart and question, carries the reference answers for scoring, and can include evidence labels. The evidence-labeling procedure restricts labels to questions grounded in a unique, identifiable table cell with a readable value.

[Probe generation](../src/groundedqa/data/probes.py) constructs questions about missing years, places, time granularity, measures, or currencies. Chart swaps hold the question text fixed and change the image. Varied held-out questions additionally test missing breakdowns, causes, and inputs from outside the chart. ChartQAPro is an external evaluation split.

## Model and evaluation

| Component | Implementation |
| --- | --- |
| Model | Pinned Qwen3-VL-2B-Instruct with a language-side QLoRA adapter |
| Prompt | Image and question in one turn, with instructions to use chart evidence or abstain |
| Output | JSON with `answer`, `abstain`, and optional `evidence` entries |
| Evidence | A series, category, and value from the chart |
| Scoring | Relaxed answer matching, exact-year normalized matching, correct and false refusals, unsupported answers, and evidence accuracy |

Base and adapted comparisons fix the prompt version, decoding options, score definitions, and case IDs. Evidence accuracy uses the labeled subset. [Evaluation settings](../configs/sft_v2_test.yaml) specify the selected SFT checkpoint and generation options. The [authoring and verification guides](data-method/) document the question-twin training experiment.

## Inference and serving

The [resolution sweep](../scripts/sweep_resolution.py) varies visual-token limits and batch size while holding the evaluation sample fixed. The [serving client](../scripts/benchmark_serving.py) submits streaming requests and records time to first token, total latency, and throughput after warm-up. The server wrappers document the vLLM and SGLang options.

The [project README](../README.md) contains the aggregate results. Access to the private artifact repository is needed to reproduce the exact trained-checkpoint evaluation.
