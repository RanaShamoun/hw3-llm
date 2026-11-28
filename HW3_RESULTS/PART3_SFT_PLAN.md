# Part 3: Instruction Tuning (SFT) Study

## Objective
Run SFT with LoRA rank sweep (2 seeds per setting) to measure how rank affects:
1. Training dynamics (held-out loss curves)
2. Task performance changes (alignment tax)
3. Sample quality before/after

## Experimental Design

### Models to Tune
- **Qwen2.5-0.5B** (SmolLM2-360M as backup)
- Dataset: Alpaca-cleaned (2000 examples)
- Max sequence length: 384 tokens

### LoRA Rank Sweep
```
Ranks: 8, 16, 32, 64
Seeds: 2 per rank
Total configs: 8
```

### Configuration Template
```yaml
name: HW3_P3_SFT_LoRA_rank_{rank}_seed_{seed}
model: 
  name: "Qwen/Qwen2.5-0.5B"  # or HuggingFaceTB/SmolLM2-360M
  lora: true
  lora_r: {rank}  # Variable: 8, 16, 32, 64
  lora_alpha: {rank * 2}  # Standard: alpha = 2 * rank
data:
  format: alpaca
  dataset: "yahma/alpaca-cleaned"
  n_train: 2000
  n_val: 100
  max_len: 384
train:
  method: sft
  steps: 250
  batch_size: 4
  grad_accum: 4
  lr: 2e-4
  warmup_steps: 20
  eval_every: 50
  max_time_sec: 5400
  seed: {seed}  # Variable: 42, 123
```

## Execution Plan

### Step 1: Generate Configs
Create 8 YAML config files:
- `P3_SFT_qwen_rank8_seed42.yaml`
- `P3_SFT_qwen_rank8_seed123.yaml`
- `P3_SFT_qwen_rank16_seed42.yaml`
- `P3_SFT_qwen_rank16_seed123.yaml`
- ... (and so on for ranks 32, 64)

### Step 2: Run Training (Sequential or Parallel)
```bash
# Option A: Sequential (safer, predictable)
for config in nanolm/configs/hw3_part3/*.yaml; do
  python3 -m nanolm.finetune --config "$config" &
done
wait
```

Expected per-config time: 60-90 min on CPU, 20-30 min on GPU

### Step 3: Extract Results
For each run:
1. **Held-out loss curve** from `outputs/*/logs/metrics.json`
2. **Sample comparison** from `outputs/*/samples_before.txt` vs `samples_after.txt`
3. **Benchmark scores** (re-run Part 1 benchmarks on tuned model)

## Expected Outcomes

### Hypothesis
- Larger LoRA rank (more trainable params) → lower loss but risk of overfitting
- LoRA rank 16-32 likely optimal for 384-token sequences
- Minimal alignment tax (should improve, not degrade, task performance)

### Deliverables
1. **Loss curves table**: rank vs (train loss, val loss) for both seeds
2. **Sample before/after**: 3-5 examples showing instruction-following improvement
3. **Benchmark alignment tax**: MMLU scores (base vs tuned)
4. **Variance analysis**: Report std dev across 2 seeds per rank

## CPU Optimization Notes
- Current config: batch_size=4, grad_accum=4 (effective batch=16)
- For CPU: Can reduce to batch_size=2, grad_accum=2 if OOM
- Steps will adjust to maintain ~1800-2000 effective training examples
- Expect 4-5× slowdown vs GPU (but still feasible)

## Status
- [ ] Generate configs
- [ ] Run training (ranks 8, 16, 32, 64 × 2 seeds)
- [ ] Extract loss curves
- [ ] Collect before/after samples
- [ ] Run benchmark on tuned model
- [ ] Analyze alignment tax
- [ ] Write summary
