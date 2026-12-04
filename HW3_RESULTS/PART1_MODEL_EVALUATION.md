# Part 1: Evaluate Small Models (≤0.8B parameters)

**Status (2026-12-04):** B2 and FineWeb BPB were reproduced for three eligible base models using BF16 on CUDA. GPQA and IFEval were not run.

## FineWeb BPB

The P1 evaluation used the same 200 FineWeb validation documents, 1,024-token non-overlapping windows, and 570,218 validation bytes. BPB has no classification chance level; lower is better.

| Model | Parameters | BPB | Evaluated tokens |
|---|---:|---:|---:|
| HuggingFaceTB/SmolLM2-135M | 134,515,008 | 1.0100 | 128,337 |
| HuggingFaceTB/SmolLM2-360M | 361,821,120 | 0.9282 | 128,337 |
| Qwen/Qwen2.5-0.5B | 494,032,768 | 0.9512 | 124,908 |

Raw metrics are saved in the dated `*HW3_P1*` run folders under `DeepDataMiningLearning/llm/outputs/nanolm/`. The prior 2B-token dataset claim is unsupported and must not be used.

## B2 laptop benchmark

B2 used zero-shot ARC-Easy, ARC-Challenge, and HellaSwag (100 examples each); zero-shot MMLU (10 per subject across 57 subjects); and 5-shot GSM8K (30 examples). Errors below are `sqrt(p(1-p)/n)` in percentage points. Four-choice chance is 25% (approximately so for ARC, which has some questions with other numbers of choices); GSM8K is free response and has no simple multiple-choice chance level.

| Model | ARC-Easy | ARC-Challenge | HellaSwag | MMLU | GSM8K strict (5-shot) |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M | 52.0 ± 5.0% | 26.0 ± 4.4% | 45.0 ± 5.0% | 26.5 ± 1.8% | 0/30 |
| SmolLM2-360M | 69.0 ± 4.6% | 33.0 ± 4.7% | 58.0 ± 4.9% | 25.4 ± 1.8% | 2/30 |
| Qwen2.5-0.5B | 55.0 ± 5.0% | 28.0 ± 4.5% | 52.0 ± 5.0% | 50.0 ± 2.1% | 10/30 |

MMLU for the two SmolLM2 models and ARC-Challenge for all three are near chance relative to their sampling errors, so this bounded sample has limited power to rank small models closely. See `HW3_FINAL_REPORT_DRAFT.md` for the published model-card comparisons and full interpretation.

Raw B2 outputs are under `DeepDataMiningLearning/llm/outputs/nanolm/benchmarks/hw3_smol_reproduction/` and `DeepDataMiningLearning/llm/outputs/nanolm/benchmarks/hw3_sft_alignment/base/`. The reproduction uses the task settings in `DeepDataMiningLearning/llm/nanolm/configs/part3/B2_laptop.yaml`, with GSM8K batch size 1.