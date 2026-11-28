#!/bin/bash

# Part 3: SFT with LoRA rank sweep
# Start all 8 configs in background

export PATH="/home/010945389@SJSUAD/.local/bin:$PATH"

# Fix peft compatibility issue
python3 -m pip install peft==0.4.0 --quiet 2>/dev/null

echo "================================"
echo "Part 3: SFT Training with LoRA Rank Sweep"
echo "================================"
echo "Starting 8 training jobs (rank × seed combinations)"
echo "Logs will be saved to outputs/nanolm/TIMESTAMP_*"
echo ""

# Create a tracking file for all jobs
mkdir -p ../HW3_RESULTS/sft_training_logs

# Start all 8 configs sequentially (to avoid resource conflicts)
# Each job takes ~60-90 min on CPU, so total expected time: 8-12 hours
for rank in 8 16 32 64; do
  for seed in 42 123; do
    config="nanolm/configs/hw3_part3/P3_SFT_qwen_rank${rank}_seed${seed}.yaml"
    logfile="../HW3_RESULTS/sft_training_logs/rank${rank}_seed${seed}.log"
    
    echo "Starting: LoRA rank=$rank, seed=$seed"
    
    # Run in background, capture output
    python3 -m nanolm.finetune --config "$config" > "$logfile" 2>&1 &
    pid=$!
    
    # Capture PID for later monitoring
    echo "$pid rank$rank seed$seed" >> ../HW3_RESULTS/sft_training_pids.txt
    
    # Sleep between job starts to prevent simultaneous data loading
    sleep 5
    
    # Optional: Wait for first job to complete before starting next
    # This reduces memory pressure on CPU
    echo "Job started: PID=$pid"
    wait $pid
    echo "✅ Completed: rank=$rank, seed=$seed"
    echo ""
  done
done

echo "================================"
echo "All SFT training jobs complete!"
echo "================================"
echo "Results saved to:"
echo "  - outputs/nanolm/*/final_model (trained LoRA adapters)"
echo "  - outputs/nanolm/*/logs/metrics.json (training curves)"
echo "  - outputs/nanolm/*/samples_*.txt (before/after samples)"
echo ""
echo "Next: Extract results and run Part 4 (DPO)"
