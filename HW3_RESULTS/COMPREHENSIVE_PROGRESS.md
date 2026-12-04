# HW3 Part 3: Current Progress

**Last updated:** 2026-12-04
**Status:** The evaluation, scoring check, SFT rank sweep and alignment-tax measurements, DPO beta sweep, and architecture analysis have supporting outputs.

## Completed on the laptop

- **B2:** Reproduced results for SmolLM2-135M, SmolLM2-360M, and Qwen2.5-0.5B using BF16 on CUDA; the report table and chance/error-bar figure are updated.
- **FineWeb BPB:** Reproduced on the same 200 documents with P1 settings and BF16. BPB: SmolLM2-135M 1.0100, SmolLM2-360M 0.9282, Qwen2.5-0.5B 0.9512. Raw metrics are in the dated `*HW3_P1*` output folders.
- **Model-card comparisons:** Added available SmolLM2/Qwen2.5 card values and protocol caveats to the report.
- **Scoring rule:** `nanolm` and `lm_eval` match on ARC-Easy, first 300 examples: `acc=0.5967`, character `acc_norm=0.5700`. Token normalization gives 0.5533 and changes 90/300 predictions (30%).
- **Architecture:** Integrated Qwen3.5-0.8B hybrid-attention parameter and KV-cache calculations, compared with Qwen2.5-0.5B.
- **SFT:** Recovered rank-16 and rank-64 runs and completed rank-4 runs, all with two seeds. The report includes held-out loss, same-prompt samples, FineWeb bpb and B2 alignment-tax measurements.
- **DPO:** Recovered four beta runs, added the held-out accuracy/margin plot and analyzed saved samples. The runs initialize from the base model, not an SFT checkpoint.

## Submission

- Review the report and its limitations before submission.

Raw output directories are git-ignored; preserve them separately if the report must be reproducible on another machine. `HW3_RESULTS/hw3_experiment_summary.json` preserves selected metrics, configs, evaluation logs, and samples. See `HW3_FINAL_REPORT_DRAFT.md` for the report.