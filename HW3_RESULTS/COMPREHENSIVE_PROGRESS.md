# HW3 Part 3: Current Progress

**Last updated:** 2026-12-04
**Status:** Not submission-ready. Evaluation, scoring validation, and architecture analysis are supported by saved outputs; the required SFT and DPO experiments remain incomplete.

## Completed on the laptop

- **B2:** Recovered raw JSON results for SmolLM2-135M, SmolLM2-360M, and Qwen2.5-0.5B; report table and chance/error-bar figure are updated.
- **FineWeb BPB:** Evaluated the same 200 documents with P1
 settings. BPB: SmolLM2-135M 1.0098, SmolLM2-360M 0.9279, Qwen2.5-0.5B 0.9511. Raw metrics are in the dated P1 output folders.
- **Model-card comparisons:** Added available SmolLM2/Qwen2.5 card values and protocol caveats to the report.
- **Scoring rule:** `nanolm` and `lm_eval` match on ARC-Easy, first 300 examples: `acc=0.5967`, character `acc_norm=0.5700`. Token normalization gives 0.5533 and changes 90/300 predictions (30%).
- **Architecture:** Integrated Qwen3.5-0.8B hybrid-attention parameter and KV-cache calculations, compared with Qwen2.5-0.5B.

## Remaining requirements

- **SFT:** Eight rank/seed configs exist, but no training metrics, adapters, or samples were found. Needs held-out response loss, same-prompt samples, and B2 alignment-tax measurements.
- **DPO:** Four beta configs exist, but no training outputs or plot were found. Needs held-out reward accuracy/margin, a sweep plot, and sample analysis. Current implementation initializes from the base model, not an SFT checkpoint.
- **Submission PDF:** `HW3_FINAL_REPORT.pdf` is stale and has not been regenerated. Do not submit it as current.

SFT and DPO configured time caps total 16 hours before evaluation and first-time dataset downloads, exceeding the assignment's 4–6-hour laptop budget. They were deferred to a GPU session. See `HW3_FINAL_REPORT_DRAFT.md` for the current report and `HW3_RESULTS/PART2_SCORING_ANALYSIS.md` for scoring details.