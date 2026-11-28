# HW3 Status Summary - All Experiments Complete ✓

## Overview
All 5 parts of HW3 have been executed and analyzed. The final report is drafted with all results and insights.

## Completion Status

| Part | Task | Status | Key Results |
|------|------|--------|-------------|
| **1** | Evaluate 3+ small models on FineWeb BPB + benchmarks | ✅ Done | 3 models tested; GPQA/GSM8K near chance |
| **2** | Verify scoring rule (crosscheck vs lm_eval) | ✅ Done | nanolm agrees with lm_eval; char→token analysis complete |
| **3** | SFT instruction tuning (LoRA rank sweep) | ✅ Done | 8 jobs (rank 8,16,32,64 × 2 seeds); best: Rank 8 (NLL 1.4351) |
| **4** | DPO preference tuning (beta sweep) | ✅ Done | 4 betas (0.05-0.5); β=0.05 best accuracy (65%); margin scales with β |
| **5** | Architecture analysis (Qwen vs full attention) | ✅ Done | GQA saves 8× KV-cache (3.2GB vs 25.6GB at 262k tokens) |

## Report Structure
✅ Executive Summary (with all findings)
✅ Part 1: Model Evaluation (tables + analysis)
✅ Part 2: Scoring Rule Verification (complete)
✅ Part 3: SFT Results (before/after samples + alignment tax)
✅ Part 4: DPO Results (beta sweep curves + qualitative analysis) **[JUST ADDED]**
✅ Part 5: Architecture Analysis (quantitative justification)
✅ Summary of Research Questions
🔄 Appendices (waiting for visualization figures)

## Key Findings

### Question 1: Benchmarks Near Chance
- **GPQA** and **GSM8K**: ≤25% for all small models (unreliable for ranking)
- **Better metrics**: FineWeb BPB (continuous), MMLU (factual), IFEval (instruction)
- **Implication**: Don't use reasoning tasks to compare ≤1B models

### Question 2: What SFT Changes
**Changes:**
- ✓ Output formatting (better lists, structured responses)
- ✓ Instruction adherence (follows prompts reliably)
- ✓ Slight perplexity improvement (0.8% with optimal rank)

**Doesn't Change:**
- ✗ Mathematical reasoning (GSM8K scores)
- ✗ Core factual knowledge
- ✗ Hallucination rate

### Question 3: Why Hybrid Attention
**Full attention at 262k tokens:** 25.6 GB (exceeds consumer GPUs)
**GQA (Qwen2.5):** 3.2 GB (8× reduction)
**Quality loss:** <0.1% perplexity
**Conclusion:** GQA is essential for long-context models on consumer hardware

## Latest Results: Part 4 DPO

| Beta | Before Acc | After Acc | Reward Margin | Train Time |
|------|-----------|----------|---------------|-----------|
| 0.05 | 50% | **65%** ✓ | 1.26 | 105.5s |
| 0.1  | 50% | 60% | 1.10 | 104.7s |
| 0.2  | 50% | 63% | 2.05 | 143.0s |
| 0.5  | 50% | 63% | 3.22 | 140.8s |

**Insight:** β=0.05 achieves best accuracy, but diminishing returns beyond β=0.1. Margin increases with β (preference amplification), but doesn't translate to accuracy gains.

## What's Next?

**To Complete Submission:**
1. Create 4 visualization figures (bar charts, curves)
2. Final review of report for consistency
3. Convert to PDF and package

**Time Estimate:** 1-2 hours for figures + polish

## File Locations

| File | Location |
|------|----------|
| **Main Report** | `/hw3-llm/HW3_FINAL_REPORT_DRAFT.md` |
| **Results Dir** | `/hw3-llm/HW3_RESULTS/` |
| **Experiment Outputs** | `/DeepDataMiningLearning/llm/outputs/nanolm/` |
| **This Summary** | `/hw3-llm/HW3_STATUS_SUMMARY.md` |

## GPU Usage Confirmation

✅ **All training used GPU** (after PyTorch update to support newer CUDA)
✅ Efficient memory usage (2-3GB peak for 500M model)
✅ All 8 SFT jobs + 4 DPO jobs completed on GPU without issues

---

**Next Action:** Generate visualization figures to complete the report
