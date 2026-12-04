# Part 2: Scoring Rule Analysis

## Setup

- Model: `Qwen/Qwen2.5-0.5B` (FP32, CPU)
- Task: ARC-Easy test, first 300 examples, 0-shot
- Harness version: `lm_eval 0.4.13`

Commands run from `DeepDataMiningLearning/llm`:

```bash
python -m nanolm.benchmarks crosscheck Qwen/Qwen2.5-0.5B --limit 300
python -m lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B,dtype=float32 --tasks arc_easy --num_fewshot 0 --limit 300 --device cpu --batch_size 8 --output_path outputs/nanolm/scoring_crosscheck_lm_eval
```

The `lm_eval` result JSON is saved at
`../DeepDataMiningLearning/llm/outputs/nanolm/scoring_crosscheck_lm_eval/Qwen__Qwen2.5-0.5B/`.

## Results

| Metric | `nanolm` character normalization | `nanolm` token normalization | `lm_eval` |
|---|---:|---:|---:|
| Unnormalized accuracy | 0.5967 (179/300) | 0.5967 (179/300) | 0.5967 |
| Length-normalized accuracy | 0.5700 (171/300) | 0.5533 (166/300) | 0.5700 |

The character-normalized `nanolm` result agrees exactly with `lm_eval`. The
token-normalized setting changes the predicted answer on **90/300 examples
(30.0%)**. Its net accuracy is lower by 5/300 (1.7 percentage points); answer
flip rate and accuracy change are different quantities.

## Interpretation

Character normalization divides each choice's log-likelihood by its displayed
character count. Token normalization divides by the number of choice tokens
actually scored by the model. Character length and subword-token count do not
scale uniformly across answer strings, so changing the divisor can change
which choice has the highest normalized score. The observed flip count is
measured; the available output does not identify individual examples or
support claiming that every flip is a borderline case.

`lm_eval`'s normalized score matches the character-normalized implementation
for this run. Use character normalization when reproducing this harness result;
report token normalization as a separate scoring convention. The 300-example
limit is a scoring-rule check, not a full ARC-Easy benchmark estimate.
