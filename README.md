# Grounded Chart QA

A study of question answering over chart images with **Qwen3-VL-2B-Instruct**. The model returns an answer with the chart values it cites, or abstains when the chart cannot support an answer. The project covers QLoRA fine-tuning, held-out evaluation, and serving on a single NVIDIA T4.

The [methodology](docs/ARCHITECTURE.md) covers leakage checks, evidence labels, training recipes, scoring, and benchmark controls.

## Results

### Matched base and SFT comparisons

| Evaluation | Metric | Base model | SFT |
| --- | --- | ---: | ---: |
| ChartQA | Correct answers on 2,500 answerable questions | 1,875 (75.0%) | 1,978 (79.1%) |
| ChartQA | False refusals on the same 2,500 questions | 4 (0.2%) | 23 (0.9%) |
| ChartQA | Correct evidence on 741 labeled questions | 722 (97.4%) | 709 (95.7%) |
| ChartQA | Correct refusals on 994 shared unanswerable probes | 329 (33.1%) | 991 (99.7%) |
| ChartQAPro | Correct answers on 150 answerable questions | 35 (23.3%) | 34 (22.7%) |
| ChartQAPro | Unsupported answers on 299 unanswerable questions | 248 (82.9%) | 250 (83.6%) |

Answer accuracy uses the ChartQA relaxed scoring rule. The matched ChartQA probes largely use templates that check for a missing year, country, time granularity, or metric.

**SFT is the selected checkpoint for the final evaluation.** Its extended ChartQA test covers 4,155 questions, including 1,655 unanswerable questions. It gave unsupported answers on **319 of 1,655** (19.3%), including **165 of 170** (97.1%) varied held-out questions. On ChartQAPro, both models missed the same 110 answerable questions and gave unsupported answers on the same 234 unanswerable questions. Common errors include returning a visible value for the wrong measure or overlooking a missing input to a calculation.

### Experiments behind the checkpoint selection

| Experiment | Outcome |
| --- | --- |
| Prompt selection | On the same 197 validation questions, the example-based prompt matched the template prompt's normalized accuracy (74/100) and reduced unsupported answers from 25/97 to 19/97. We used it for the primary base and adapted comparisons. |
| Template probes and missing measures | The initial SFT recipe scored 1,996/2,500 on ChartQA and answered 44/47 held-out currency probes. The recipe with missing-measure probes answered 17/47, with answer accuracy of 1,978/2,500. We selected that checkpoint. |
| Chart descriptions and chart swaps | On matched validation slices, this recipe reduced unsupported answers on chart swaps from 12/50 to 2/50. Varied held-out errors moved from 31/36 to 30/36, and false refusals on answerable questions phrased like probes rose from 13/382 to 17/382. |
| Question twins and an explicit answerability check | Unsupported answers on varied validation questions fell from 45/50 to 29/50. Accuracy fell from 75/100 to 70/100, wording-test false refusals rose from 13/382 to 30/382, and ChartQAPro unsupported answers rose from 250/299 to 255/299. |
| DPO | On shared validation questions, accuracy stayed at 75/100 and unsupported answers on held-out currency probes rose from 18/32 to 25/32. The DPO checkpoint is available for comparison. |

A text-only classifier flagged 393 of 438 missing-granularity probes and 351 of 464 missing-year probes for the initial training mix. This shows why high refusal rates on templated probes alone are weak evidence of chart grounding.

### Serving on one NVIDIA T4

| Engine | Requests/s at concurrency 1 | Requests/s at concurrency 4 | p95 request latency at concurrency 4 |
| --- | ---: | ---: | ---: |
| vLLM 0.34.0 | 0.29 | 1.02 | 4.43 s |
| SGLang 1.0.0 | 0.29 | 0.82 | 6.07 s |

Both engines used the same nine held-out questions on eight charts at each concurrency, after an untimed warm-up. A separate resolution sweep used the same 108 questions at each of six visual-token cap and batch-size combinations. At batch size 4, raising the cap from 128 to 512 lowered unsupported answers from 36/84 to 20/84 and throughput from 0.86 to 0.70 cases/s.

## Setup

Use Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Install model dependencies with `uv sync --extra train`. Reproducing the selected-checkpoint evaluation requires approved access to the gated Hugging Face repository.

## Repository guide

| Location | Purpose |
| --- | --- |
| [src/groundedqa/](src/groundedqa/) | Data preparation, prompting, inference, scoring, and training |
| [configs/](configs/) | Training and evaluation settings |
| [scripts/](scripts/) | Training, evaluation, resolution sweep, and serving entry points |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Methodology and reproduction guide |
| [tests/](tests/) | Unit tests with synthetic chart fixtures |

Some model-specific tests require the pinned processor or training dependencies in the local environment.

## Data and model artifacts

GitHub hosts the source and the aggregate results in this README. The [gated Hugging Face repository](https://huggingface.co/Parth0124/vlm-grounded-chart-qa) holds adapters, generated data, run artifacts, and the [full evaluation report](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/blob/main/reports/final/REPORT.md). Request access on the model page for the owner's approval.

| Training method | Checkpoint |
| --- | --- |
| SFT | [SFT](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/tree/main/adapters/sft), selected for the final evaluation |
| DPO | [DPO](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/tree/main/adapters/dpo), evaluated on validation |
| GRPO | No checkpoint available |

Upstream sources are [ChartQA](https://huggingface.co/datasets/ahmed-masry/ChartQA), [ChartQAPro](https://huggingface.co/datasets/ahmed-masry/ChartQAPro), and [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
