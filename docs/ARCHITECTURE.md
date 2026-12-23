# Methodology

Grounded Chart QA evaluates whether a vision-language model can answer questions from a chart image, cite the values it used, and abstain when the chart lacks the requested information. The [README](../README.md#results) contains the aggregate results.

## Data, leakage checks, and labels

[ChartQA preparation](../scripts/prepare_chartqa.py) converts the pinned upstream chart release into canonical records. Each record identifies the chart and question, carries the reference answers for scoring, and can include evidence labels. It preserves the upstream split assignments and keeps human-written and machine-generated questions identifiable for slice-level scoring.

The [leakage audit](../src/groundedqa/data/leakage.py) groups charts across splits by chart ID, image digest, identical normalized tables, and matching titles and table values. Perceptual hashes flag nearby images for review. The official test split takes priority for confirmed duplicates, then validation, then training. The manifest records exclusions, and the training and evaluation loaders apply them before selecting cases.

[Evidence labels](../src/groundedqa/data/evidence.py) are attached when a readable value maps to a unique table cell and the question identifies the category and, for multi-series charts, the series. Evidence is scored on that labeled subset.

### Answerability probes

| Probe | What varies |
| --- | --- |
| Missing year, place, time granularity, measure, or currency | Change the information requested by an answerable question while keeping the original chart. Measure and currency probes use recorded review decisions. |
| Chart swap | Keep the question fixed and change to a visually and semantically similar chart that lacks the answer. |
| Varied held-out | Write questions about missing breakdowns, causes, inputs, comparisons, or values beyond the chart. These test whether abstention transfers beyond templates. |
| Question twins | Pair a question about missing information with close wording on charts that can answer it. Retain a close answerable question for the original chart where possible. |

The question-twin [writing and verification guides](data-method/) describe the image-first review, evidence requirements, and independent verification. The assembly script retains a unit when its author and verifier agree and the table-backed answers pass the code checks. Currency, hypothetical questions, and outside comparisons are held out of the relevant training mixes.

### External evaluation

[ChartQAPro preparation](../scripts/prepare_chartqapro.py) retains eligible single-turn chart-only questions, including unanswerable questions and a fixed-seed sample of answerable factoids. It excludes near-duplicate charts found in ChartQA with a 256-bit perceptual hash and a distance threshold of six. The ChartQAPro cases are used for external evaluation.

## Model, prompt, and training

The pinned base is [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). The prompt passes the image and question in one user turn. The response has three fields. `answer` contains a short answer or null, `abstain` records the decision, and `evidence` lists cited series, categories, and values. The prompt comparison on validation used a JSON template, instructions in words, and instructions with examples. The selected example-based prompt is shared by the main base, SFT, and DPO comparisons.

| Recipe | Training procedure |
| --- | --- |
| [Selected SFT](../configs/sft_v2.yaml) | Rank-16 QLoRA on the language projections, 4-bit base loading, FP16 training, one epoch, seed 13, learning rate 2e-4, effective batch size 16, and a 2,048-token sequence limit. Mixes reference answers with probes for missing years, places, time granularity, and measures. Currency is held out. |
| [Template-only comparison](../configs/sft_full.yaml) | Earlier SFT recipe with missing-year, missing-place, and missing-granularity probes. |
| [Chart descriptions and swaps](../configs/sft_v3.yaml) | Trains a chart description before the answer and adds chart swaps to the training mixture. |
| [Question twins and explicit checks](../configs/sft_v4.yaml) | Continues from the selected SFT adapter using written pairs and replay. The reply states what the question needs, what the chart contains, and whether they match. |
| [DPO](../configs/dpo_v1.yaml) | Starts from and references the selected SFT adapter. A disjoint training-question pool supplies preferred and rejected replies. Preferred replies preserve chart-supported answers or abstain when information is missing. The objective uses DPO with beta 0.1 and a chosen-reply negative-log-likelihood term of weight 1.0. |
| GRPO | No training run or checkpoint in this study. |

SFT supervises assistant reply tokens. The loss masks evidence text for examples that lack evidence labels, so the lack of a label does not train the model to omit a citation. Training records capture input IDs, configuration, and source revisions.

## Evaluation and checkpoint selection

Matched base and adapted evaluations fix the example IDs, image policy, prompt, decoding, parser, and scoring. The chart-description and question-twin experiments vary the training data and response format together, so their comparisons measure the complete recipes.

- **ChartQA relaxed accuracy** uses a 5% relative tolerance for eligible numeric references and a case-insensitive match for other answers. The normalized variant additionally handles formatting differences and requires exact years.
- **Evidence accuracy** checks whether the predicted citations cover the labeled cells using both category and series where applicable.
- **Correct refusal** counts a parsed abstention on an unanswerable question. **False refusal** counts it on an answerable question.
- **Unsupported answer** counts a parsed answer on an unanswerable question. Invalid or malformed output has its own metric. Plain-text fallback is recorded separately.
- The [wording check](../scripts/shortcut_check.py) fits a text-only TF-IDF classifier to distinguish probes from answerable questions and calibrates its threshold on validation. It estimates how much information about answerability is available from wording alone.

The [selected test configuration](../configs/sft_v2_test.yaml) uses greedy decoding and a 384-token output budget. The primary matched ChartQA comparison uses the shared test set. The extended SFT evaluation adds chart-swap and varied held-out slices. External ChartQAPro runs use a common 1,280 visual-token cap.

Checkpoint selection considers answer accuracy, false refusals on answerable questions phrased like probes, and whether abstention transfers to varied and external questions. The explicit-check candidate was judged on paired cases against the selected SFT baseline, with thresholds for accuracy, false refusals, and transfer defined before comparing outcomes.

## Serving experiments

The [resolution sweep](../scripts/sweep_resolution.py) evaluates visual-token caps of 128, 256, and 512 at batch sizes 1 and 4. Each setting uses the same question IDs. Batch latency includes preprocessing and generation, throughput is measured across the evaluation loop, and peak memory is the PyTorch GPU allocation.

The [streaming client](../scripts/benchmark_serving.py) measures request latency and throughput at concurrency levels 1 and 4 on one NVIDIA T4. Each engine processes the same questions with the same image bytes, prompt, and SFT weights. Timings exclude the warm-up request. They report client-observed time to first token, total latency, and completed requests divided by elapsed wall-clock time.

## Reproduction entry points

The [README quickstart](../README.md#running-it-yourself) fetches the public ChartQA release, builds the canonical records and probes, and runs the training path locally; none of it needs the gated repository. Request access to the [gated artifact repository](https://huggingface.co/Parth0124/vlm-grounded-chart-qa) only for the trained adapters, reviewed probe files, and original run manifests. Configs refer to inputs through `${DATA_DIR}`, so one config runs unchanged on a local checkout, a Kaggle kernel (`/tmp`) or a Modal volume (`/vol`); set it to `artifacts` locally.

| Task | Entry point |
| --- | --- |
| Prepare approved ChartQA inputs and the split manifest | [prepare_chartqa.py](../scripts/prepare_chartqa.py) |
| Rebuild the external ChartQAPro evaluation subset | [prepare_chartqapro.py](../scripts/prepare_chartqapro.py) |
| Fine-tune with the selected SFT or DPO recipe | [train_sft.py](../scripts/train_sft.py), [train_dpo.py](../scripts/train_dpo.py) |
| Generate predictions and score the test slices | [evaluate.py](../scripts/evaluate.py), [selected test config](../configs/sft_v2_test.yaml), [additional slices](../configs/sft_v2_test_new_slices.yaml) |
| Repeat the resolution and streaming measurements | [sweep_resolution.py](../scripts/sweep_resolution.py), [benchmark_serving.py](../scripts/benchmark_serving.py) |

The [full evaluation report](https://huggingface.co/Parth0124/vlm-grounded-chart-qa/blob/main/reports/final/REPORT.md) links the manifests and recorded measurements used for each comparison.
