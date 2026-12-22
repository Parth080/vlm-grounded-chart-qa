# Grounded Chart QA

A study of question answering over chart images with **Qwen3-VL-2B-Instruct**. The model returns an answer with the chart values it cites, or abstains when the chart cannot support an answer. The project covers QLoRA fine-tuning, held-out evaluation, and serving on a single NVIDIA T4.

## Results

### Matched base and SFT comparisons

| Evaluation | Metric | Base model | SFT |
| --- | --- | ---: | ---: |
| ChartQA | Correct answers on 2,500 answerable questions | 1,875 (75.0%) | 1,978 (79.1%) |
| ChartQA | Correct refusals on 994 shared unanswerable probes | 329 (33.1%) | 991 (99.7%) |
| ChartQAPro | Correct answers on 150 answerable questions | 35 (23.3%) | 34 (22.7%) |
| ChartQAPro | Unsupported answers on 299 unanswerable questions | 248 (82.9%) | 250 (83.6%) |

Answer accuracy uses the ChartQA relaxed scoring rule. The matched ChartQA probes largely use templates that check for a missing year, country, time granularity, or metric.

**SFT is the selected checkpoint for the final evaluation.** Its extended ChartQA test covers 4,155 questions, including 1,655 unanswerable questions. It gave unsupported answers on **319 of 1,655** (19.3%), including **165 of 170** (97.1%) varied held-out questions. On ChartQAPro, both models missed the same 110 answerable questions and gave unsupported answers on the same 234 unanswerable questions. Common errors include returning a visible value for the wrong measure or overlooking a missing input to a calculation.

### Serving on one NVIDIA T4

| Engine | Requests/s at concurrency 1 | Requests/s at concurrency 4 | p95 request latency at concurrency 4 |
| --- | ---: | ---: | ---: |
| vLLM 0.34.0 | 0.29 | 1.02 | 4.43 s |
| SGLang 1.0.0 | 0.29 | 0.82 | 6.07 s |

Both engines used the same nine held-out charts at each concurrency, after an untimed warm-up. A separate resolution sweep used the same 108 questions at each of six visual-token cap and batch-size combinations. At batch size 4, raising the cap from 128 to 512 lowered unsupported answers from 36/84 to 20/84 and throughput from 0.86 to 0.70 cases/s.

## Setup

Use Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Install model dependencies with `uv sync --extra train`. Access to the private Hugging Face repository is required to reproduce the selected-checkpoint evaluation.

## Repository guide

| Location | Purpose |
| --- | --- |
| [src/groundedqa/](src/groundedqa/) | Data preparation, prompting, inference, scoring, and training |
| [configs/](configs/) | Training and evaluation settings |
| [scripts/](scripts/) | Training, evaluation, resolution sweep, and serving entry points |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Data flow, experimental controls, and evaluation procedure |
| [tests/](tests/) | Unit tests with synthetic chart fixtures |

Some model-specific tests require the pinned processor or training dependencies in the local environment.

## Data and model artifacts

GitHub hosts the source and the aggregate results in this README. The [private Hugging Face repository](https://huggingface.co/Parth0124/vlm-grounded-chart-qa) holds adapters, generated data, run artifacts, and the [full evaluation report](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/blob/main/reports/final/REPORT.md).

| Training method | Checkpoint |
| --- | --- |
| SFT | [SFT](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/tree/main/adapters/sft), selected for the final evaluation |
| DPO | [DPO](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/tree/main/adapters/dpo), evaluated on validation |
| GRPO | No checkpoint available |

Upstream sources are [ChartQA](https://huggingface.co/datasets/ahmed-masry/ChartQA), [ChartQAPro](https://huggingface.co/datasets/ahmed-masry/ChartQAPro), and [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
