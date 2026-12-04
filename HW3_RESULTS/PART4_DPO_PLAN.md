# Part 4: DPO Study Plan and Status

**Status (2026-12-04): Not run.** No DPO metrics, logs, samples, or beta-sweep plot were found. Earlier expected-result numbers were hypotheses, not observed results, and have been removed from the main report.

## Current per-beta configuration

The four configs in `DeepDataMiningLearning/llm/nanolm/configs/hw3_part4/` use Qwen2.5-0.5B with a fresh LoRA rank-16 adapter, `trl-lib/ultrafeedback_binarized`, 500 training pairs, 100 held-out pairs, score gap at least 1.5, max length 384, 100 steps, batch size 4, gradient accumulation 4, learning rate 5e-4, and beta values 0.05, 0.1, 0.2, and 0.5. Each run has a 3,600-second cap. The dataset is not cached.

**Initialization caveat:** The YAML comments refer to a best SFT checkpoint, but `finetune.py` initializes the base model and creates a new LoRA adapter; it does not load an SFT adapter. The reference is the base model with the adapter disabled. Runs with the current implementation must therefore be reported as base-initialized DPO unless checkpoint-loading behavior is implemented and validated.

## Evidence still required

- Held-out reward accuracy and margin for each beta
- A beta-sweep plot of reward accuracy and margin
- Before/after samples with matched prompts and qualitative analysis

The four DPO caps plus eight SFT caps total 16 hours before evaluation and data downloads. Defer these runs to GPU; see `HW3_FINAL_REPORT_DRAFT.md` for the report status.