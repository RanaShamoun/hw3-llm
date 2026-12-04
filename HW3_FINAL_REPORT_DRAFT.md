# HW3 Part 3 — Report

- **Student:** Rana Shamoun
- **Date:** 2026-12-04
- **Assignment:** Working with Modern LLMs (Part 3)
- **Models:** SmolLM2-135M, SmolLM2-360M, and Qwen2.5-0.5B for evaluation; Qwen3.5-0.8B for architecture analysis

---

## Executive Summary

This report addresses three questions:
1. How well do small models perform on standard benchmarks?
2. What does instruction tuning (SFT + DPO) change, and what stays the same?
3. Why are hybrid-attention models necessary?

**Key Findings:**
- In the B2 reproduction, the smallest models were near 25% chance on MMLU and ARC-Challenge, while Qwen2.5-0.5B scored 50.0% on MMLU. GSM8K was free-response and evaluated on only 30 examples, so it has no 25% multiple-choice chance baseline.
- FineWeb BPB on the same 200 validation documents was 1.0100 (SmolLM2-135M), 0.9282 (SmolLM2-360M), and 0.9512 (Qwen2.5-0.5B), using BF16 on CUDA.
- `nanolm` character-normalized ARC-Easy scoring matched `lm_eval` exactly. Token normalization changed 90 of 300 predicted answers (30%).
- Saved SFT and DPO runs were found on this machine, including metrics, logs, adapters and samples. The missing rank-4 SFT runs and B2 alignment-tax measurements were completed.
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

**B2 benchmark settings:**

| Benchmark | Scored metric | Few-shot | Evaluated examples | Chance level |
|-----------|---------------|----------|--------------------|--------------|
| ARC-Easy | Length-normalized log-likelihood accuracy (`acc_norm`) | 0-shot | 100 | 25% (4 choices) |
| ARC-Challenge | Length-normalized log-likelihood accuracy (`acc_norm`) | 0-shot | 100 | 25% (4 choices) |
| HellaSwag | Length-normalized log-likelihood accuracy (`acc_norm`) | 0-shot | 100 | 25% (4 choices) |
| MMLU | Log-likelihood accuracy (`acc`) | 0-shot | 10 per subject × 57 = 570 | 25% (4 choices) |
| GSM8K | Strict exact match | 5-shot | 30 | No simple multiple-choice chance baseline |

This table describes the B2 run only; it did not include GPQA or IFEval. The reproduction uses the task settings in [`B2_laptop.yaml`](./DeepDataMiningLearning/llm/nanolm/configs/part3/B2_laptop.yaml), BF16 on CUDA and batch size 1 for GSM8K. The `lm_eval` version is 0.4.2. The local raw JSONs are in `outputs/nanolm/benchmarks/hw3_smol_reproduction/` and `outputs/nanolm/benchmarks/hw3_sft_alignment/base/`.

### 1.3 Results

**FineWeb BPB evaluation:** The three eligible models were evaluated on the same 200 FineWeb validation documents, with 1,024-token non-overlapping windows.

| Model | Parameters | FineWeb validation BPB | Evaluated tokens | Validation bytes |
|-------|-----------:|-----------------------:|----------------:|------------------:|
| SmolLM2-135M | 134.5M | 1.0100 | 128,337 | 570,218 |
| SmolLM2-360M | 361.8M | 0.9282 | 128,337 | 570,218 |
| Qwen2.5-0.5B | 494.0M | 0.9512 | 124,908 | 570,218 |

These results were rerun with BF16 on CUDA using the FineWeb shard/tokenizer configured in `P1_eval_bpb.yaml`; BPB has no classification-style chance level. The previous draft's 2B-token claim was not supported by this run. Raw `metrics.json` files are in the local, git-ignored `outputs/nanolm/*HW3_P1*/` directories.

**B2 laptop reproduction:**

| Model | ARC-Easy `acc_norm` (n=100) | ARC-Challenge `acc_norm` (n=100) | HellaSwag `acc_norm` (n=100) | MMLU `acc` (n=570) | GSM8K strict exact match (n=30, 5-shot) |
|-------|-----------------------------:|----------------------------------:|-------------------------------:|-------------------:|----------------------------------------:|
| SmolLM2-135M | 52.0% ± 5.0 pp | 26.0% ± 4.4 pp | 45.0% ± 5.0 pp | 26.5% ± 1.8 pp | 0.0% ± 0.0 pp |
| SmolLM2-360M | 69.0% ± 4.6 pp | 33.0% ± 4.7 pp | 58.0% ± 4.9 pp | 25.4% ± 1.8 pp | 6.7% ± 4.6 pp |
| Qwen2.5-0.5B | 55.0% ± 5.0 pp | 28.0% ± 4.5 pp | 52.0% ± 5.0 pp | 50.0% ± 2.1 pp | 33.3% ± 8.6 pp |

Errors are the requested binomial standard errors, `sqrt(p(1-p)/n)`, in percentage points. MMLU uses 570 questions total; each other task uses the sample count shown in its column. The zero plug-in standard error for 0/30 correct is not evidence that the estimate is precise. ARC has some questions with a number of choices other than four, so 25% is an approximate random-choice reference.

![B2 benchmark scores with binomial standard errors and approximate four-choice chance](./HW3_RESULTS/b2_gpu_reproduced.png)

### 1.4 Analysis & Discussion

#### Finding: Chance-level performance depends on the task

- MMLU is near its 25% four-choice chance level for SmolLM2-135M (26.5%) and SmolLM2-360M (25.4%). Qwen2.5-0.5B scores 50.0% on this run.
- ARC-Challenge scores are 26–33% normalized accuracy, only modestly above the approximate 25% chance level. With 100 examples per model and standard errors around 4.4–4.7 percentage points, these results do not support fine-grained ranking of the models.
- All three models score above chance on ARC-Easy and HellaSwag in this sample.
- GSM8K strict exact match ranges from 0/30 to 10/30. It is a free-response benchmark, so the four-choice 25% baseline does not apply; the 30-example sample also makes estimates noisy.

**Implication:** The observed MMLU and ARC-Challenge scores show why near-chance tasks have limited power to distinguish small models: apparent differences can be comparable to sampling error. These are B2 laptop-sample results, not evidence about GPQA or IFEval, which were not run in this configuration.

#### Comparison with published model-card results

The SmolLM2 model cards report zero-shot results unless otherwise noted and state that they use Lighteval. The SmolLM2-360M card also includes Qwen2.5-0.5B as a comparison model. These values are useful references, but they are not all directly comparable to this bounded B2 run.

| Model | Benchmark | B2 result | Published card result |
|-------|-----------|----------:|----------------------:|
| SmolLM2-360M | HellaSwag | 58.0% (`acc_norm`, n=100) | 54.5% |
| SmolLM2-360M | MMLU | 25.4% (`acc`, n=570) | 35.8% (MMLU cloze) |
| SmolLM2-360M | GSM8K | 6.7% (5-shot strict match, n=30) | 3.2% (5-shot) |
| Qwen2.5-0.5B | HellaSwag | 52.0% (`acc_norm`, n=100) | 51.2% |
| Qwen2.5-0.5B | MMLU | 50.0% (`acc`, n=570) | 33.7% (MMLU cloze) |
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
python -m lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B,dtype=float32 --tasks arc_easy --num_fewshot 0 --limit 300 --device cuda --batch_size 8 --output_path outputs/nanolm/hw3_crosscheck_lm_eval_300
```

**Experiment 2: normalization change.** `mc_accuracy` reports both character- and token-normalized predictions. Character normalization divides by the choice's character count; token normalization divides by the number of scored model tokens.

### 2.3 Results

| Metric | `nanolm` character | `nanolm` token | `lm_eval` |
|---|---:|---:|---:|
| Unnormalized accuracy | 0.5967 (179/300) | 0.5967 (179/300) | 0.5967 |
| Length-normalized accuracy | 0.5700 (171/300) | 0.5533 (166/300) | 0.5700 |

Character-normalized `nanolm` agrees exactly with `lm_eval` on both metrics. Changing to token normalization changes the selected answer on **90/300 questions (30.0%)**; the net normalized-accuracy change is 5/300 (1.7 percentage points). A prediction-flip rate is not the same as the accuracy difference.

Both commands were rerun on December 4; the scorer's console output and `lm_eval` JSON are saved locally under `outputs/nanolm/hw3_crosscheck_300.log` and `outputs/nanolm/hw3_crosscheck_lm_eval_300/`, respectively. Agreement here is on aggregate accuracy; it does not by itself establish that every per-question prediction agrees.

The two divisors measure different things: character count is based on the displayed choice string, while token count depends on how the model tokenizer segments that string. Choices whose character lengths and scored-token counts have different relative proportions can change ranking after normalization. This bounded 300-question result should not be treated as a full ARC-Easy estimate.

---

## Part 3: Instruction Tuning (SFT with LoRA)

### 3.1 Study and held-out answer loss

The required LoRA-rank study uses ranks 4, 16 and 64 with seeds 42 and 123. The model is Qwen2.5-0.5B; `yahma/alpaca-cleaned` supplies 2,000 training examples and 100 disjoint held-out examples. Each run uses 250 steps, batch size 4, gradient accumulation 4, learning rate 2e-4, max length 384 and LoRA alpha twice the rank. The rank-16 and rank-64 runs were recovered locally; the two rank-4 runs were performed on December 4 using the same settings. Runs use the same fixed data split.

| Rank | Before NLL | After NLL, seed 42 | After NLL, seed 123 | Mean after NLL |
|---:|---:|---:|---:|---:|
| 4 | 1.6304 | 1.4349 | 1.4344 | 1.4347 |
| 16 | 1.6304 | 1.4401 | 1.4426 | 1.4413 |
| 64 | 1.6304 | 1.4919 | 1.4968 | 1.4943 |

NLL is mean negative log-likelihood per held-out answer token; lower is better. All six final losses are lower than the base loss on this split. Rank 4 has the lowest mean in these two seeds; this small study does not establish a general optimum. Individual metrics, configs, logs and adapters are saved in the git-ignored `DeepDataMiningLearning/llm/outputs/nanolm/*P3_SFT*/` directories. Earlier runs recorded a dirty code revision, so the exact historical code is not recoverable from the commit alone.

### 3.2 Same-prompt samples and alignment tax

For rank 4, seed 42, the same prompt was used before and after tuning:

**Prompt:** Translate 'good morning' into Spanish and Chinese.

**Before (excerpt):** “¡Hola! ¡Hola! ¡Hola! ¡Hola! ¡Hola! ¡Hola! …”

**After (excerpt):** “Good morning in Spanish is "Buenos días" and in Chinese is "早安". However, it's important to note that the translation of "good morning" in English is "Good morning" and in Chinese is "早安".”

The tuned answer begins with correct translations but then repeats itself. On the Paris prompt, both before and after correctly identify the capital; the tuned sample incorrectly calls the Eiffel Tower “annual.” On the haiku prompt, the tuned sample repeatedly reproduces the same lines. Thus these examples show a changed response and some improvement in the translation's opening, not reliable elimination of repetition or factual errors. Full before/after samples are in the rank-4 seed-42 run directory.

The alignment-tax evaluation uses the same questions and settings for the base and all six adapters. Benchmark accuracies are percentages, GSM8K is strict exact match, and bpb is bits per byte.

| Model | FineWeb bpb | ARC-Easy | ARC-Challenge | HellaSwag | MMLU | GSM8K |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0.9512 | 55.0 | 28.0 | 52.0 | 50.0 | 33.3 |
| Rank 4, seed 42 | 0.9542 | 55.0 | 30.0 | 50.0 | 49.5 | 33.3 |
| Rank 4, seed 123 | 0.9534 | 55.0 | 28.0 | 52.0 | 50.2 | 30.0 |
| Rank 16, seed 42 | 0.9589 | 54.0 | 33.0 | 52.0 | 48.2 | 23.3 |
| Rank 16, seed 123 | 0.9587 | 59.0 | 27.0 | 50.0 | 49.3 | 30.0 |
| Rank 64, seed 42 | 0.9803 | 52.0 | 33.0 | 51.0 | 47.5 | 10.0 |
| Rank 64, seed 123 | 0.9805 | 58.0 | 33.0 | 55.0 | 48.8 | 23.3 |

FineWeb bpb worsens from 0.9512 to 0.9534–0.9805 across adapters on the same 200 documents. Rank 4 leaves ARC-Easy unchanged in both seeds and MMLU close to its base score. Rank 64 decreases GSM8K from 10/30 correct to 3/30 and 7/30 and lowers MMLU by 1.2–2.5 percentage points. Other scores move in both directions. These small, paired samples show observed changes, not a statistically established general alignment tax; GSM8K in particular has only 30 questions. B2 JSON outputs are under `outputs/nanolm/benchmarks/hw3_sft_alignment/`; adapter bpb metrics are in `outputs/nanolm/hw3_sft_fineweb_bpb.json`.

---

## Part 4: Preference Tuning (DPO)

### 4.1 Study and recovered results

The saved runs use `trl-lib/ultrafeedback_binarized`, 500 training pairs, 100 held-out pairs, a minimum chosen/rejected score gap of 1.5, max sequence length 384, 100 steps, seed 42, and beta values 0.05, 0.1, 0.2, and 0.5. The assignment requires 0.05, 0.1 and 0.5; 0.2 is an additional setting. Metrics and samples are in the local, git-ignored `DeepDataMiningLearning/llm/outputs/nanolm/*P4_DPO*/` run directories. The recorded code revision was dirty, so the exact historical code cannot be reconstructed from the commit alone.

**Initialization caveat:** Although the YAML comments refer to a best SFT checkpoint, the current `finetune.py` loader initializes the base Qwen2.5-0.5B model and creates a fresh LoRA adapter; it does not load an SFT adapter. The current DPO implementation uses the adapter-disabled base model as its reference. Therefore, a run with the current code/configs must be described as base-initialized DPO, not DPO initialized from the SFT checkpoint.

| Beta | Before reward accuracy | After reward accuracy | After reward margin | Policy prefers chosen, before → after |
|---:|---:|---:|---:|---:|
| 0.05 | 0.50 | 0.65 | 1.259 | 0.60 → 0.63 |
| 0.10 | 0.50 | 0.60 | 1.101 | 0.60 → 0.62 |
| 0.20 | 0.50 | 0.63 | 2.047 | 0.60 → 0.62 |
| 0.50 | 0.50 | 0.63 | 3.220 | 0.60 → 0.63 |

![DPO held-out reward accuracy and margin by beta](./HW3_RESULTS/dpo_beta_sweep.png)

The initial reward accuracy is 0.5 because the policy and reference initially coincide and ties count as half correct. The margin is beta-scaled, so its increase is not by itself evidence that a larger beta produces a better policy. With only one seed and 100 pairs, the differences in accuracy do not establish an optimal beta. Policy preference for the chosen answer changes by only 2–3 percentage points.

For the identical prompt “Translate 'good morning' into Spanish and Chinese,” the base sample repeatedly says “¡Hola!”; after DPO at beta 0.1 it gives “buenos días” but also incorrectly gives “你好” for Chinese and later contradicts itself. Beta 0.2 repeats an incorrect Chinese translation, and beta 0.5 also gives an incorrect Chinese translation. The base and DPO samples both identify Paris as the capital of France. These are illustrative individual outputs, not a population-wide quality assessment, and show that correct facts and repetition or errors can persist. Full samples are saved alongside each run's metrics.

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
and 128-wide keys/values, the recurrent state is approximately
`18 × 16 × 128 × 128 × 4 bytes = 18.9 MB` in FP32 (about 9.4 MB in BF16).
The config specifies `mamba_ssm_dtype: float32`; the estimate excludes the
additional fixed convolution state and other cache metadata. Unlike a KV
cache, this recurrent state does not grow with sequence length.

### 5.4 Why hybrid attention exists

Qwen3.5-0.8B replaces full attention in 18 of 24 layers with fixed-state linear
attention, while retaining six full-attention layers. Its native context is
262k tokens; at that length, those six full-attention layers require 3.221 GB
of KV cache, versus 12.885 GB if all 24 layers used the same full-attention
dimensions, plus approximately 18.9 MB of FP32 recurrent state. Hybrid
attention therefore makes long contexts more practical by limiting the number
of layers whose cache grows with context length; it does not eliminate the
remaining linear KV-cache growth.

Sources: [Qwen3.5-0.8B config](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json),
[Qwen2.5-0.5B config](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/config.json), and
`DeepDataMiningLearning/llm/TUTORIAL_nanolm.md`, §3.3.

---

## Summary of Answers

### Question 1: Benchmarks Near Chance

**Answer:**
- In this B2 run, MMLU was near its 25% four-choice chance level for SmolLM2-135M (26.5%) and SmolLM2-360M (25.4%); Qwen2.5-0.5B scored 50.0%.
- ARC-Challenge normalized accuracy was 26–33%, with standard errors near 4.4–4.7 percentage points on 100 examples.
- GSM8K strict exact match ranged from 0/30 to 10/30. Because GSM8K is free-response, 25% multiple-choice chance does not apply.
- These short-sample, near-chance results have limited power to rank models closely. GPQA and IFEval were not part of this B2 run, so no conclusions about them are drawn here.

### Question 2: What SFT Changes and Doesn't

Held-out response NLL fell from 1.6304 to 1.4344–1.4968 across the required SFT ranks and seeds, while FineWeb bpb worsened from 0.9512 to 0.9534–0.9805. Rank 4 left ARC-Easy at 55% in both seeds; rank 64's GSM8K score fell from 33.3% to 10.0% and 23.3% on 30 questions. The saved samples show a changed response but also continued repetition and factual mistakes. DPO raised reward accuracy from the tie baseline of 0.50 to 0.60–0.65 across the saved beta runs, while policy preference changed by only 2–3 points; the sample at beta 0.1 still contains translation errors.

### Question 3: Why Hybrid-Attention Exists

**Answer:**
- Qwen3.5-0.8B uses 6 full-attention and 18 fixed-state linear-attention layers.
- At 262k tokens its full-attention KV cache is 3.221 GB, compared with
  12.885 GB for a same-dimension 24-layer full-attention configuration, plus
  about 18.9 MB of FP32 recurrent state (excluding convolution state).
- The full-attention Qwen2.5-0.5B baseline also uses 0.403 GB at its native
  32k context; its 262k figure is only an extrapolation. Thus the quantitative
  benefit here is the hybrid model's extended native context with fewer
  growing KV caches, not a universal claim that hybrid always uses less cache.

---

## Appendices

### A: Hyperparameter Configurations

The two-seed SFT study and four-value DPO beta sweep are documented in Sections 3 and 4. Saved per-run configs and metrics provide the settings and measurements.

### B: Supplementary Figures & Tables

**Key Results Visualizations:**

The following results are presented in the main report sections:

1. **Part 1 - B2 Model Evaluation** (Section 1.3)
   - Recovered scores and standard errors for all three eligible models
   - Figure with four-choice chance baselines; no chance line for free-response GSM8K

2. **Part 2 - Scoring Validation** (Section 2.3)
   - Crosscheck equivalence verification
   - Character vs token normalization flip rates

3. **Part 3 - SFT**
   - Two-seed held-out response loss and same-prompt samples
   - B2 alignment-tax comparison

4. **Part 4 - DPO**
   - Held-out reward accuracy and margin across beta values
   - Before/after qualitative samples and beta-sweep plot

5. **Part 5 - Architecture Analysis** (Section 5)
   - Component parameter counts and KV-cache comparison

**Note:** Both figures were generated from local saved metrics.

---

**Report Status:** The required experiments and analyses are documented above. Selected metrics, configs, evaluation logs, and samples are in [`hw3_experiment_summary.json`](./HW3_RESULTS/hw3_experiment_summary.json). Full raw output directories and adapters are git-ignored; preserve them separately for reproducibility.
**Last Updated:** 2026-12-04
