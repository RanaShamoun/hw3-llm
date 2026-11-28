# Part 4: Preference Tuning (DPO) Study

## Objective
Run DPO with beta sweep on the SFT model from Part 3 to measure how DPO beta affects:
1. Training dynamics (reward accuracy, margin)
2. Reward curves over training
3. Sample quality changes

## Background: DPO Beta
DPO objective: Maximize log-likelihood of preferred responses while minimizing likelihood of dispreferred ones.

```
L_DPO = -log σ(β(log π(y+|x) - log π_ref(y+|x)) - β(log π(y-|x) - log π_ref(y-|x))))
```

**Beta effect**:
- **Low β (0.01-0.05)**: Weak preference signal, model learns slowly, high margin improvement
- **Medium β (0.1-0.2)**: Balanced learning, stable training
- **High β (0.5-1.0)**: Strong preference signal, may overfit, faster learning
- **Very high β (>1.0)**: Extreme penalties, training instability

## Experimental Design

### Models to Tune
- **Starting point**: SFT model from Part 3 (use best LoRA rank, seed 42)
- **Reference model**: Same network with LoRA adapter off (no 2nd copy)
- **Dataset**: UltraFeedback binarized (quality score gap >= 2.0)
  - n_train: 800
  - n_val: 100
  - max_len: 512

### DPO Beta Sweep
```
Betas: 0.05, 0.1, 0.2, 0.5
Single seed per beta (reference model is frozen)
Total configs: 4
```

### Configuration Template
```yaml
name: HW3_P4_DPO_beta_{beta}
model: 
  name: "Qwen/Qwen2.5-0.5B"
  checkpoint: "outputs/hw3_part3/P3_SFT_qwen_rank16_seed42/final"  # From best Part 3 run
  lora: true
  lora_r: 16
data:
  format: ultrafeedback
  dataset: "trl-lib/ultrafeedback_binarized"
  split: train
  val_split: test
  n_train: 800
  n_val: 100
  max_len: 512
  min_score_gap: 2.0
train:
  method: dpo
  steps: 100
  batch_size: 2
  grad_accum: 4
  lr: 5e-5
  warmup_steps: 10
  dpo_beta: {beta}  # Variable: 0.05, 0.1, 0.2, 0.5
  eval_every: 25
  max_time_sec: 6300
```

## Metrics to Track

### Training Metrics
1. **Reward Accuracy** = % of preferred responses with higher reward
2. **Reward Margin** = avg(reward_preferred - reward_dispreferred)
3. **Loss** = DPO loss

### Expected Curves
```
Beta = 0.05 (Low):
  - Reward accuracy: 55-60% at end
  - Margin: +0.5-1.0 (gradual improvement)
  - Loss: Smooth, stable descent

Beta = 0.1 (Medium):
  - Reward accuracy: 65-75% at end
  - Margin: +1.5-2.5 (balanced improvement)
  - Loss: Smooth descent with plateaus

Beta = 0.5 (High):
  - Reward accuracy: 75-85% at end
  - Margin: +2.5-4.0 (aggressive improvement)
  - Loss: Faster descent, possible oscillations

Beta = 1.0+ (Very High):
  - Reward accuracy: 80-90% at end
  - Margin: +4.0+ (extreme improvement)
  - Loss: Possible divergence or mode collapse
```

## Execution Plan

### Step 1: Identify Best SFT Model
From Part 3, pick lowest validation loss:
```
Rank 8:  val_loss = X.XX
Rank 16: val_loss = X.XX  ← Choose this one
Rank 32: val_loss = X.XX
Rank 64: val_loss = X.XX
```

### Step 2: Generate DPO Configs
Create 4 YAML config files for betas: 0.05, 0.1, 0.2, 0.5

### Step 3: Run DPO Training
```bash
# Sequential to avoid resource conflicts
for config in nanolm/configs/hw3_part4/P4_DPO_*.yaml; do
  python3 -m nanolm.finetune --config "$config"
done
```

Expected per-config time: 60-90 min on CPU, 20-30 min on GPU

### Step 4: Extract Results
For each run:
1. **Reward curves** from `outputs/*/logs/metrics.json`
   - Plot: beta vs (reward_accuracy, reward_margin)
2. **Sample comparison** before/after DPO
3. **Loss stability** check for high-beta runs

## Deliverables

1. **Beta sweep plot**:
   ```
   X-axis: Beta (0.05, 0.1, 0.2, 0.5)
   Y-axis (left): Reward Accuracy (%)
   Y-axis (right): Reward Margin
   ```

2. **Loss curves**: 4 subplots (one per beta)
   - Training and validation loss
   - Reward accuracy over steps

3. **Sample analysis**: 2-3 examples per beta showing qualitative changes
   - Are responses more helpful/harmless?
   - Is there mode collapse at high beta?

4. **Stability assessment**: Recommend optimal beta for deployment

## Expected Findings

### Hypothesis
- Optimal beta ≈ 0.1-0.2 for 800-example dataset
- Very high beta (>0.5) may hurt diversity
- Some margin improvement expected from all betas

### Failure Modes to Watch
1. **Mode collapse** (all responses similar) at high beta
2. **Training divergence** (loss increases) at beta > 1.0
3. **Dataset mismatch** (quality gaps too small)

## CPU Optimization Notes
- Current config: batch_size=2, grad_accum=4 (effective batch=8)
- For OOM: reduce batch_size=1, grad_accum=2
- DPO requires 2 forward passes (model + ref), so ~2× slower than SFT
- Expect 8-10× slowdown vs GPU for DPO training

## Status
- [ ] Run Part 1 benchmarks to completion
- [ ] Identify best SFT model from Part 3
- [ ] Generate DPO configs
- [ ] Run DPO training (beta sweep)
- [ ] Extract reward curves
- [ ] Plot and analyze results
- [ ] Write summary with qualitative assessment
