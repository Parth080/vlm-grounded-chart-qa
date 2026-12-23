# Grounded Chart QA

[![CI](https://github.com/Parth080/vlm-grounded-chart-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Parth080/vlm-grounded-chart-qa/actions/workflows/ci.yml)

Can a small vision-language model tell you when a chart *cannot* answer your question?

This study fine-tunes **Qwen3-VL-2B-Instruct** to answer questions about chart images, cite the values it read, and abstain when the chart does not support an answer. It covers QLoRA fine-tuning, held-out and external evaluation, and serving on a single NVIDIA T4.

## The main finding

Teaching a model to refuse is easy. Teaching it to refuse *for the right reason* is not.

The selected checkpoint declines **991 of 994 (99.7%)** templated unanswerable questions — the kind built by swapping a year, place, or measure in an answerable question. On questions written to ask for genuinely absent information in varied ways, the same checkpoint still answers **165 of 170 (97.1%)** of them.

A text-only classifier explains the gap: fitted on the training mix and shown no chart at all, it recognises **393 of 438** missing-granularity probes and **351 of 464** missing-year probes from wording alone. A high refusal rate on templated probes is therefore weak evidence that a model is reading the chart. Two later recipes attacked this directly — one adding chart descriptions and chart swaps, one adding question twins and an explicit answerability check — and each traded accuracy or false refusals for partial gains. Details are in [checkpoint selection](#experiments-behind-the-checkpoint-selection).

## What a reply looks like

The model returns one JSON object: a short answer, an abstention flag, and the chart values it used. These four cases are from the final test run.

```jsonc
// Supported answer — the value is read off the chart and cited.
"What is the value of Slovenia in the graph?"
{"answer": "1", "abstain": false,
 "evidence": [{"series": "", "category": "Slovenia", "value": "1"}]}

// Correct refusal — the chart shows units sold, not revenue.
"How much revenue did these units bring in 2019?"
{"answer": null, "abstain": true, "evidence": []}

// Unsupported answer — a cause is not on the chart, but it answered anyway,
// and cited an unrelated value. This is the dominant remaining failure.
"Why did retail sales drop in April 2020?"
{"answer": "Coronavirus (COVID-19)", "abstain": false,
 "evidence": [{"series": "", "category": "Apr '20", "value": "6.27"}]}

// Wrong refusal — answerable, but declined.
"What company has the highest annual income from sponsorship deals?"
{"answer": null, "abstain": true, "evidence": []}
```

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

Each recipe above was judged against the varied held-out and external slices, not against templated refusal rates, because the shortcut classifier showed those rates are recoverable from wording alone.

### Serving on one NVIDIA T4

| Engine | Requests/s at concurrency 1 | Requests/s at concurrency 4 | p95 request latency at concurrency 4 |
| --- | ---: | ---: | ---: |
| vLLM 0.34.0 | 0.29 | 1.02 | 4.43 s |
| SGLang 1.0.0 | 0.29 | 0.82 | 6.07 s |

Both engines used the same nine held-out questions on eight charts at each concurrency, after an untimed warm-up. A separate resolution sweep used the same 108 questions at each of six visual-token cap and batch-size combinations. At batch size 4, raising the cap from 128 to 512 lowered unsupported answers from 36/84 to 20/84 and throughput from 0.86 to 0.70 cases/s.

## Setup

Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync        # core library
uv run pytest  # 200 pass on synthetic chart fixtures; no network, no model download
```

The 21 skipped tests need `--extra train` and a locally cached Qwen3-VL processor; they
skip cleanly without it.

Two optional extras: `uv sync --extra train` adds torch, transformers and peft for loading
and training the model, and `uv sync --extra analysis` adds scikit-learn and scipy for the
text-only shortcut check. Note that `uv sync --extra X` *replaces* the installed extras, so
pass every extra you want in one command.

Copy `.env.example` to `.env` only if you intend to use the Modal or Kaggle runners or publish
artifacts; none of it is needed for anything below.

## Running it yourself

The trained adapters live in the gated repository, but the pipeline itself runs end to end on
the public upstream release, with no access request and no GPU.

**1. Fetch ChartQA** (public, GPL-3.0, about 1 GB):

```bash
uv run python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download('ahmed-masry/ChartQA', 'ChartQA Dataset.zip', \
repo_type='dataset', local_dir='artifacts/raw/chartqa')"
unzip -q "artifacts/raw/chartqa/ChartQA Dataset.zip" -d artifacts/raw/chartqa
```

**2. Build the canonical records, split manifest and probes:**

```bash
uv run python scripts/prepare_chartqa.py --root "artifacts/raw/chartqa/ChartQA Dataset"
```

This converts 32,719 questions over 20,882 charts, runs the cross-split leakage audit, and
generates the answerability probes. It writes `artifacts/data/chartqa/examples.jsonl`, the
manifest under `data/manifests/`, and a run record under `artifacts/runs/`.

**3. Check the training path on your own machine** (CPU or Apple MPS, no 4-bit, about 30
seconds — it verifies batching, answer-only label masking, LoRA setup and checkpoint resume
rather than producing a usable model):

```bash
uv sync --extra train
uv run python scripts/train_sft.py --config configs/sft_smoke_local.yaml
```

Every script takes `--help`. The real runs use the same entry points with a T4 config, listed
with their recipes in the [methodology](docs/ARCHITECTURE.md#reproduction-entry-points).

## Repository guide

| Location | Purpose |
| --- | --- |
| [src/groundedqa/](src/groundedqa/) | Data preparation, prompting, inference, scoring, and training |
| [configs/](configs/) | Training and evaluation settings |
| [scripts/](scripts/) | Training, evaluation, resolution sweep, and serving entry points |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Methodology and reproduction guide |
| [tests/](tests/) | Unit tests with synthetic chart fixtures |
| [.github/workflows/](.github/workflows/) | CI: lint, formatting and tests on every push |
| [.env.example](.env.example) | Template for the optional runner and publishing credentials |

Some model-specific tests require the pinned processor or training dependencies in the local environment.

## Data and model artifacts

GitHub hosts the source and the aggregate results in this README. The [gated Hugging Face repository](https://huggingface.co/Parth0124/vlm-grounded-chart-qa) holds adapters, generated data, run artifacts, and the [full evaluation report](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/blob/main/reports/final/REPORT.md). Request access on the model page for the owner's approval.

| Training method | Checkpoint |
| --- | --- |
| SFT | [SFT](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/tree/main/adapters/sft), selected for the final evaluation |
| DPO | [DPO](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/tree/main/adapters/dpo), evaluated on validation |
| GRPO | No checkpoint available |

## References

Upstream sources, used under their own licences:

- Masry et al., *ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning*, ACL Findings 2022 — [dataset](https://huggingface.co/datasets/ahmed-masry/ChartQA) (GPL-3.0). Source of the charts, questions, and reference answers.
- Masry et al., *ChartQAPro: A More Diverse and Challenging Benchmark for Chart Question Answering*, ACL Findings 2025 — [dataset](https://huggingface.co/datasets/ahmed-masry/ChartQAPro) (MIT). Used only for external evaluation, never for training.
- Qwen team, [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). The pinned base model.
