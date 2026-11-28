# Part 3: SFT Training - RUNNING

**Status**: Part 3 SFT LoRA rank sweep training IN PROGRESS  
**Started**: 2026-11-28 12:18 UTC  
**Current Job**: rank=8, seed=42 (1 of 8)  
**Expected completion**: ~12-16 hours total wall time

## Training Configuration

| Setting | Value |
|---------|-------|
| Model | Qwen2.5-0.5B (384M params) |
| Method | SFT (Supervised Fine-Tuning) |
| LoRA Config | Rank={8,16,32,64} × Alpha={2×rank}, targets all linear layers |
| Dataset | Alpaca-cleaned (yahma/alpaca-cleaned) |
| Train examples | 2000 |
| Val examples | 100 |
| Batch size | 4 (gradient accum 4 = effective 16) |
| Learning rate | 2e-4 |
| Steps | 250 (warmup 20 steps) |
| Eval interval | Every 50 steps |
| Seeds | 42, 123 (for variance measurement) |

## Jobs Scheduled

1. ✅ rank=8, seed=42 - **RUNNING**
2. ⏳ rank=8, seed=123
3. ⏳ rank=16, seed=42
4. ⏳ rank=16, seed=123
5. ⏳ rank=32, seed=42
6. ⏳ rank=32, seed=123
7. ⏳ rank=64, seed=42
8. ⏳ rank=64, seed=123

## Monitoring

Check status anytime with:
```bash
bash MONITOR_SFT.sh
```

Or manually:
```bash
# Check process
ps aux | grep finetune | grep -v grep

# Check metrics
find DeepDataMiningLearning/llm/outputs/nanolm -name "metrics.json" -newer /tmp | xargs -I {} sh -c 'echo "{}:"; tail -1 {}'

# Check samples
find DeepDataMiningLearning/llm/outputs/nanolm -name "samples_*.txt" | xargs ls -lh
```

## Technical Notes

- **Fixed issue**: peft compatibility with torch.distributed → downgraded to peft==0.4.0
- **Device**: CPU (CUDA_VISIBLE_DEVICES="") - GPU unavailable due to RTX 5080 incompatibility
- **Precision**: fp32 on CPU (slower but stable)
- **Memory**: ~4.2 GB per job
- **Speed**: CPU training much slower than GPU (~60-90 min per job vs ~10-15 min on GPU)

## Next Steps

1. Monitor Part 1 benchmarks (should complete within 1-2 hours)
2. Wait for all 8 SFT jobs to complete (~12-16 hours)
3. Extract metrics and create:
   - Training loss curves (rank sweep)
   - Before/after samples (qualitative analysis)
   - Validation loss curves
   - Measure alignment tax (benchmark scores after SFT)
4. Launch Part 4 (DPO) with best checkpoint

## Results Location

- Checkpoints: `DeepDataMiningLearning/llm/outputs/nanolm/TIMESTAMP_*/final_model/`
- Metrics: `DeepDataMiningLearning/llm/outputs/nanolm/TIMESTAMP_*/logs/metrics.json`
- Samples: `DeepDataMiningLearning/llm/outputs/nanolm/TIMESTAMP_*/samples_before.txt` & `samples_after.txt`
- Logs: `HW3_RESULTS/sft_training_logs/rankX_seedY.log`
