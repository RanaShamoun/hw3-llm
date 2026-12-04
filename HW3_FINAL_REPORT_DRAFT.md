# HW3 Part 3 — Final Report Template

- **Student:** Rana Shamoun
- **Date:** 2026-12-04
- **Assignment:** Working with Modern LLMs (Part 3)
- **Models:** SmolLM2-135M, SmolLM2-360M, and Qwen2.5-0.5B for evaluation; Qwen3.5-0.8B for architecture analysis

---

## Executive Summary

This draft records the completed laptop evaluation, scoring-rule check, and architecture analysis, while clearly marking the remaining tuning experiments:
1. How well do small models perform on standard benchmarks?
2. What does instruction tuning (SFT + DPO) change, and what stays the same?
3. Why are hybrid-attention models necessary?

**Key Findings:**
- In the B2 laptop run, the smallest models were near 25% chance on MMLU and ARC-Challenge, while Qwen2.5-0.5B scored 50.5% on MMLU. GSM8K was free-response and evaluated on only 30 examples, so it has no 25% multiple-choice chance baseline.
- FineWeb BPB on the same 200 validation documents was 1.0098 (SmolLM2-135M), 0.9279 (SmolLM2-360M), and 0.9511 (Qwen2.5-0.5B).
- `nanolm` character-normalized ARC-Easy scoring matched `lm_eval` exactly. Token normalization changed 90 of 300 predicted answers (30%).
- **SFT and DPO are not completed:** no raw logs, metrics, samples, or adapters support the earlier draft claims.
- Qwen3.5-0.8B's hybrid attention uses 3.221 GB KV cache at 262k tokens versus 12.885 GB for a same-dimension all-full-attention configuration, plus a small fixed recurrent state.

---

## Part 1: Model Evaluation

### 1.1 Research Question

**Which benchmarks are below or near chance for small models, and what does that imply about using them to compare small models?**

### 1.2 Methodology

**Models evaluated in the B2 laptop run (all ≤0.8B parameters):**
- HuggingFaceTB/SmolLM2-135M (134.5M parameters)
- HuggingFaceTB/SmolLM2-360M (361.8M parameters)
- Qwen/Qwen2.5-0.5B (494.0M parameters)

**B2 benchmark settings recovered from the saved run configuration and result JSONs:**

| Benchmark | Scored metric | Few-shot | Evaluated examples | Chance level |
|-----------|---------------|----------|--------------------|--------------|
| ARC-Easy | Length-normalized log-likelihood accuracy (`acc_norm`) | 0-shot | 100 | 25% (4 choices) |
| ARC-Challenge | Length-normalized log-likelihood accuracy (`acc_norm`) | 0-shot | 100 | 25% (4 choices) |
| HellaSwag | Length-normalized log-likelihood accuracy (`acc_norm`) | 0-shot | 100 | 25% (4 choices) |
| MMLU | Log-likelihood accuracy (`acc`) | 0-shot | 10 per subject × 57 = 570 | 25% (4 choices) |
| GSM8K | Strict exact match | 5-shot | 30 | No simple multiple-choice chance baseline |

This table describes the B2 run only; it did not include GPQA or IFEval. The configuration and raw per-model outputs are in [`B2_laptop.yaml`](./DeepDataMiningLearning/llm/nanolm/configs/part3/B2_laptop.yaml) and [`outputs/nanolm/benchmarks/laptop`](./DeepDataMiningLearning/llm/outputs/nanolm/benchmarks/laptop/).

### 1.3 Results

**FineWeb BPB evaluation:** The three eligible models were evaluated on the same 200 FineWeb validation documents, with 1,024-token non-overlapping windows.

| Model | Parameters | FineWeb validation BPB | Evaluated tokens | Validation bytes |
|-------|-----------:|-----------------------:|----------------:|------------------:|
| SmolLM2-135M | 134.5M | 1.0098 | 128,337 | 570,218 |
| SmolLM2-360M | 361.8M | 0.9279 | 128,337 | 570,218 |
| Qwen2.5-0.5B | 494.0M | 0.9511 | 124,908 | 570,218 |

These results use the FineWeb shard/tokenizer configured in `P1_eval_bpb.yaml`; BPB has no classification-style chance level. The previous draft's 2B-token claim was not supported by this run. Raw `metrics.json` files are in the dated P1 run directories under `DeepDataMiningLearning/llm/outputs/nanolm/`.

**B2 laptop results recovered from the saved JSON outputs:**

| Model | ARC-Easy `acc_norm` (n=100) | ARC-Challenge `acc_norm` (n=100) | HellaSwag `acc_norm` (n=100) | MMLU `acc` (n=570) | GSM8K strict exact match (n=30, 5-shot) |
|-------|-----------------------------:|----------------------------------:|-------------------------------:|-------------------:|----------------------------------------:|
| SmolLM2-135M | 51.0% ± 5.0 pp | 27.0% ± 4.5 pp | 45.0% ± 5.0 pp | 25.3% ± 1.8 pp | 0.0% ± 0.0 pp |
| SmolLM2-360M | 69.0% ± 4.6 pp | 33.0% ± 4.7 pp | 57.0% ± 5.0 pp | 27.2% ± 1.9 pp | 3.3% ± 3.3 pp |
| Qwen2.5-0.5B | 55.0% ± 5.0 pp | 28.0% ± 4.5 pp | 52.0% ± 5.0 pp | 50.5% ± 2.0 pp | 33.3% ± 8.8 pp |

Errors are the standard errors reported in the `lm_eval` JSON output. MMLU uses 570 questions total; each other task uses the sample count shown in its column. The zero GSM8K standard error for SmolLM2-135M is the reported bootstrap result for 0/30 correct, not evidence that the estimate is precise.

![B2 laptop benchmark scores. Whiskers show the standard errors reported by lm_eval; dashed lines mark 25% chance for four-choice tasks only.](./HW3_RESULTS/b2_laptop_benchmarks.png)

### 1.4 Analysis & Discussion

#### Finding: Chance-level performance depends on the task

- MMLU is near its 25% four-choice chance level for SmolLM2-135M (25.3%) and SmolLM2-360M (27.2%). Qwen2.5-0.5B scores 50.5% on this run.
- ARC-Challenge scores are 27–33% normalized accuracy, only modestly above the 25% chance level. With 100 examples per model and standard errors around 4.5–4.7 percentage points, these results do not support fine-grained ranking of the models.
- All three models score above chance on ARC-Easy and HellaSwag in this sample.
- GSM8K strict exact match ranges from 0/30 to 10/30. It is a free-response benchmark, so the four-choice 25% baseline does not apply; the 30-example sample also makes estimates noisy.

**Implication:** The observed MMLU and ARC-Challenge scores show why near-chance tasks have limited power to distinguish small models: apparent differences can be comparable to sampling error. These are B2 laptop-sample results, not evidence about GPQA or IFEval, which were not run in this configuration.

#### Comparison with published model-card results

The SmolLM2 model cards report zero-shot results unless otherwise noted and state that they use Lighteval. The SmolLM2-360M card also includes Qwen2.5-0.5B as a comparison model. These values are useful references, but they are not all directly comparable to this bounded B2 run.

| Model | Benchmark | B2 result | Published card result |
|-------|-----------|----------:|----------------------:|
| SmolLM2-360M | HellaSwag | 57.0% (`acc_norm`, n=100) | 54.5% |
| SmolLM2-360M | MMLU | 27.2% (`acc`, n=570) | 35.8% (MMLU cloze) |
| SmolLM2-360M | GSM8K | 3.3% (5-shot strict match, n=30) | 3.2% (5-shot) |
| Qwen2.5-0.5B | HellaSwag | 52.0% (`acc_norm`, n=100) | 51.2% |
| Qwen2.5-0.5B | MMLU | 50.5% (`acc`, n=570) | 33.7% (MMLU cloze) |
| Qwen2.5-0.5B | GSM8K | 33.3% (5-shot strict match, n=30) | 33.4% (5-shot) |

Sources: [SmolLM2-360M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M), which reports both SmolLM2-360M and Qwen2.5-0.5B, and [SmolLM2-135M model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M). The 135M card's benchmark table reports a SmolLM2-135M-8k variant rather than the exact B2 checkpoint, so it is not included as a direct numeric comparison.

The B2 MMLU run is 0-shot but samples only 10 questions per subject; its `acc` is multiple-choice log-likelihood accuracy, while the card labels its result “MMLU cloze.” HellaSwag uses length-normalized log-likelihood in B2; card-level evaluator and normalization details are not fully specified in the table. GSM8K is 5-shot in both, but B2 uses only 30 questions, so a few answers materially change its score. All B2 models are base checkpoints, scored without a chat template; Qwen2.5 has no thinking-mode setting. These protocol and sample-size differences make the close HellaSwag/GSM8K matches informative but make the MMLU gaps unsuitable as a like-for-like comparison.

---

## Part 2: Scoring Rule Validation

### 2.1 Research Question

**Are nanolm crosscheck and lm_eval equivalent? What happens when we normalize by tokens instead of characters?**

### 2.2 Methodology

**Experiment 1: Crosscheck equivalence.** Ran Qwen2.5-0.5B on ARC-Easy test, first 300 examples, in both implementations:

```bash
python -m nanolm.benchmarks crosscheck Qwen/Qwen2.5-0.5B --limit 300
python -m lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B,dtype=float32 --tasks arc_easy --num_fewshot 0 --limit 300 --device cpu --batch_size 8 --output_path outputs/nanolm/scoring_crosscheck_lm_eval
```

**Experiment 2: normalization change.** `mc_accuracy` reports both character- and token-normalized predictions. Character normalization divides by the choice's character count; token normalization divides by the number of scored model tokens.

### 2.3 Results

| Metric | `nanolm` character | `nanolm` token | `lm_eval` |
|---|---:|---:|---:|
| Unnormalized accuracy | 0.5967 (179/300) | 0.5967 (179/300) | 0.5967 |
| Length-normalized accuracy | 0.5700 (171/300) | 0.5533 (166/300) | 0.5700 |

Character-normalized `nanolm` agrees exactly with `lm_eval` on both metrics. Changing to token normalization changes the selected answer on **90/300 questions (30.0%)**; the net normalized-accuracy change is 5/300 (1.7 percentage points). A prediction-flip rate is not the same as the accuracy difference.

The two divisors measure different things: character count is based on the displayed choice string, while token count depends on how the model tokenizer segments that string. Choices whose character lengths and scored-token counts have different relative proportions can change ranking after normalization. This bounded 300-question result should not be treated as a full ARC-Easy estimate.

---

## Part 3: Instruction Tuning (SFT with LoRA)

### 3.1 Status and configured study

**Status: Not run in this CPU pass.** No raw SFT logs, metrics, generated samples, or adapters were found. The earlier draft's rank-sweep numbers and before/after samples had no supporting raw artifacts and have been removed; they must not be used as experimental findings.

The configured study is a LoRA rank sweep (ranks 8, 16, 32, and 64), with two seeds (42 and 123) per rank: eight runs total. The configs use Qwen2.5-0.5B and specify `yahma/alpaca-cleaned`, 2,000 training examples, 100 held-out examples, 250 steps, batch size 4, gradient accumulation 4, learning rate 2e-4, and max sequence length 384. Each run is capped at 5,400 seconds. The configs are in `DeepDataMiningLearning/llm/nanolm/configs/hw3_part3/`.

Held-out response NLL and same-prompt before/after samples remain unmeasured. The alignment tax is also unmeasured: it requires scoring each trained adapter on the same B2 tasks and comparing against the Qwen2.5-0.5B base-model results in Section 1.3. No claims about SFT effects or unchanged capabilities are supported yet.

---

## Part 4: Preference Tuning (DPO)

### 4.1 Status and configured study

**Status: Not run in this CPU pass.** No raw DPO logs, held-out reward metrics, samples, or beta-sweep plot were found. The earlier draft's DPO scores and qualitative claims had no supporting raw artifacts and have been removed; they must not be reported as results.

The per-beta configs specify `trl-lib/ultrafeedback_binarized`, 500 training pairs, 100 held-out pairs, a minimum chosen/rejected score gap of 1.5, max sequence length 384, 100 steps, and beta values 0.05, 0.1, 0.2, and 0.5. Each run is capped at 3,600 seconds. The configs are in `DeepDataMiningLearning/llm/nanolm/configs/hw3_part4/`; the dataset is not cached and must be downloaded for these runs.

**Initialization caveat:** Although the YAML comments refer to a best SFT checkpoint, the current `finetune.py` loader initializes the base Qwen2.5-0.5B model and creates a fresh LoRA adapter; it does not load an SFT adapter. The current DPO implementation uses the adapter-disabled base model as its reference. Therefore, a run with the current code/configs must be described as base-initialized DPO, not DPO initialized from the SFT checkpoint.

The configured caps total up to 16 hours for the eight SFT and four DPO runs, before evaluation or first-time dataset downloads. They were deferred to a GPU session rather than run beyond the assignment's stated 4–6-hour laptop budget. Held-out reward accuracy/margin, sample comparisons, and the required beta-sweep plot remain unmeasured; no conclusions about DPO effects are supported yet.

---
## Part 5: Reading a Hybrid-Attention Architecture

### 5.1 Models and method

I inspected `Qwen/Qwen3.5-0.8B` and compared it with the similarly sized,
full-attention `Qwen/Qwen2.5-0.5B`. Configuration values come from their model
configs; parameter counts are for the language model (Qwen3.5's vision encoder
is excluded). KV calculations assume batch size one, BF16 keys and values, and
omit cache metadata.

### 5.2 Configuration and parameters per component

| Model | Total LM parameters | Layers | Attention layout | Hidden | MLP width | Q/KV heads | Head dim | Vocab | Native context |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 752,393,024 | 24 (18 linear, 6 full) | hybrid | 1,024 | 3,584 | 8 / 2 | 256 (full-attn) | 248,320 | 262,144 |
| Qwen2.5-0.5B | 494,032,768 | 24 full | full attention with GQA | 896 | 4,864 | 14 / 2 | 64 | 151,936 | 32,768 |

| Component | Qwen3.5-0.8B | Qwen2.5-0.5B |
|---|---:|---:|
| Embedding/output (tied) | 254,279,680 (33.8%) | 136,134,656 (27.6%) |
| Full softmax attention | 44,043,264 (5.9%) | 44,067,840 (8.9%) |
| Linear attention | 189,778,752 (25.2%) | 0 |
| MLP / experts | 264,241,152 (35.1%) | 313,786,368 (63.5%) |
| Norms and other | 50,176 (<0.1%) | 43,904 (<0.1%) |

Embedding/output parameters are counted once because both configs tie the
word embeddings. Both models use grouped-query attention (GQA), where the KV
head count is smaller than the query-head count.

### 5.3 KV-cache arithmetic

For full-attention layers:

`KV bytes = 2 (key and value) × full-attention layers × KV heads × head_dim × context × 2 bytes`

| Model / comparison | At 32,768 tokens | At 262,144 tokens |
|---|---:|---:|
| Qwen3.5-0.8B hybrid (6 full-attention layers) | 402,653,184 B = 0.403 GB | 3,221,225,472 B = 3.221 GB |
| Qwen3.5-0.8B if all 24 layers were full attention with the same dimensions | 1.611 GB | 12.885 GB |
| Qwen2.5-0.5B full attention + GQA (24 layers) | 0.403 GB | 3.221 GB* |

`*` Qwen2.5-0.5B's 262,144-token value is a linear extrapolation beyond its
32,768-token native context.

At 32k, Qwen2.5-0.5B happens to have the same KV size as Qwen3.5-0.8B: it has
four times as many full-attention layers but a four-times smaller head
dimension. The controlled, same-dimension comparison shows the hybrid
architecture's direct cache saving: 3.221 GB instead of 12.885 GB at 262k, a
four-fold reduction.

The 18 Gated DeltaNet layers instead retain a fixed state. With 16 key heads
and 128-wide keys/values, the state is approximately
`18 × 16 × 128 × 128 × 4 bytes = 18.9 MB` in FP32 (about 9.4 MB in BF16);
unlike a KV cache, it does not grow with sequence length.

### 5.4 Why hybrid attention exists

Qwen3.5-0.8B replaces full attention in 18 of 24 layers with fixed-state linear
attention, while retaining six full-attention layers. Its native context is
262k tokens; at that length, those six full-attention layers require 3.221 GB
of KV cache, versus 12.885 GB if all 24 layers used the same full-attention
dimensions, plus approximately 9.4 MB of BF16 recurrent state. Hybrid
attention therefore makes long contexts more practical by limiting the number
of layers whose cache grows with context length; it does not eliminate the
remaining linear KV-cache growth.

Sources: [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B),
[Qwen2.5-0.5B model card](https://huggingface.co/Qwen/Qwen2.5-0.5B), and
`DeepDataMiningLearning/llm/TUTORIAL_nanolm.md`, §3.3.

---

## Summary of Answers

### Question 1: Benchmarks Near Chance

**Answer:**
- In this B2 run, MMLU was near its 25% four-choice chance level for SmolLM2-135M (25.3%) and SmolLM2-360M (27.2%); Qwen2.5-0.5B scored 50.5%.
- ARC-Challenge normalized accuracy was 27–33%, with standard errors near 4.5–4.7 percentage points on 100 examples.
- GSM8K strict exact match ranged from 0/30 to 10/30. Because GSM8K is free-response, 25% multiple-choice chance does not apply.
- These short-sample, near-chance results have limited power to rank models closely. GPQA and IFEval were not part of this B2 run, so no conclusions about them are drawn here.

### Question 2: What SFT Changes and Doesn't

**Not answered yet.** The previous draft's SFT and DPO claims were unsupported by raw outputs and have been removed. The report needs the two-seed SFT run, before/after samples, held-out response loss, B2 alignment-tax comparison, and DPO beta sweep before it can draw evidence-based conclusions.

### Question 3: Why Hybrid-Attention Exists

**Answer:**
- Qwen3.5-0.8B uses 6 full-attention and 18 fixed-state linear-attention layers.
- At 262k tokens its full-attention KV cache is 3.221 GB, compared with
  12.885 GB for a same-dimension 24-layer full-attention configuration, plus
  about 9.4 MB of BF16 recurrent state.
- The full-attention Qwen2.5-0.5B baseline also uses 0.403 GB at its native
  32k context; its 262k figure is only an extrapolation. Thus the quantitative
  benefit here is the hybrid model's extended native context with fewer
  growing KV caches, not a universal claim that hybrid always uses less cache.

---

## Appendices

### A: Hyperparameter Configurations

The configured two-seed SFT study and four-value DPO beta sweep are documented in Sections 3 and 4. Their YAML files are the authoritative settings; no tuning results are currently available.

### B: Supplementary Figures & Tables

**Key Results Visualizations:**

The following results are presented in the main report sections:

1. **Part 1 - B2 Model Evaluation** (Section 1.3)
   - Recovered scores and standard errors for all three eligible models
   - Figure with four-choice chance baselines; no chance line for free-response GSM8K

2. **Part 2 - Scoring Validation** (Section 2.3)
   - Crosscheck equivalence verification
   - Character vs token normalization flip rates

3. **Part 3 - SFT** (pending)
   - Two-seed held-out response loss and same-prompt samples
   - B2 alignment-tax comparison

4. **Part 4 - DPO** (pending)
   - Held-out reward accuracy and margin across beta values
   - Before/after qualitative samples and beta-sweep plot

5. **Part 5 - Architecture Analysis** (Section 5)
   - Component parameter counts and KV-cache comparison

**Note:** The B2 figure is regenerated from saved results. No SFT/DPO figures are included because those experiments have not been run.

---

**Report Status:** Not submission-ready. B2, FineWeb BPB, model-card comparisons, scoring-rule validation, and architecture analysis are integrated from evidence. SFT and DPO remain incomplete; the prior unsupported claims have been removed. The submission PDF has not been regenerated.
**Last Updated:** 2026-12-04
