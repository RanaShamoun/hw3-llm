# Part 3: SFT Execution Status

**Status (2026-12-04): Not run.** The earlier tracker marked rank 8, seed 42 as running, but no SFT metrics, logs, samples, or adapters were found in the inspected output folders. Treat that earlier running status and the report's former SFT results as stale; they are not experimental evidence.

## Configured study

Eight configs exist for Qwen2.5-0.5B: LoRA ranks 8, 16, 32, and 64, with seeds 42 and 123 per rank. They use Alpaca-cleaned (2,000 training examples and 100 validation examples), max length 384, 250 steps, batch size 4, gradient accumulation 4, learning rate 2e-4, and a 5,400-second cap per run. See `DeepDataMiningLearning/llm/nanolm/configs/hw3_part3/` for exact settings.

The configured caps sum to 12 hours for the SFT sweep alone. Alpaca is not cached, so a first run must download it. SFT was deferred to a GPU session rather than run beyond the assignment's 4–6-hour laptop budget.

## Evidence still required

- Held-out response NLL for each seed/rank
- Before/after samples using the same prompts
- B2 task scores on each trained adapter versus the base model (alignment tax)
- Analysis of seed variation and any overfitting

Do not treat planned or expected outcomes as results. The main status is in `HW3_FINAL_REPORT_DRAFT.md`.