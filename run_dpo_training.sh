#!/bin/bash
# Part 4: DPO Training with Beta Sweep
# Runs 4 DPO training jobs with different beta values

set -e

export PATH="/home/010945389@SJSUAD/.local/bin:$PATH"

# Fix peft compatibility issue
python3 -m pip install peft==0.4.0 --quiet 2>/dev/null

echo "================================"
echo "Part 4: DPO Training with Beta Sweep"
echo "================================"
echo "Starting 4 DPO jobs (beta sweep)"
echo "Logs will be saved to DeepDataMiningLearning/llm/outputs/nanolm/TIMESTAMP_*"
echo ""

cd DeepDataMiningLearning/llm

# Beta values for sweep
BETAS=(0.05 0.1 0.2 0.5)

# Track all job PIDs
PIDS=()

for BETA in "${BETAS[@]}"; do
    CONFIG="nanolm/configs/hw3_part4/P4_DPO_qwen_beta${BETA}.yaml"
    
    if [ ! -f "$CONFIG" ]; then
        echo "❌ Config not found: $CONFIG"
        echo "   Run: bash create_dpo_configs.sh"
        exit 1
    fi
    
    echo "Starting: DPO beta=$BETA"
    
    # Run training in background
    python3 -m nanolm.finetune --config "$CONFIG" > /tmp/dpo_beta${BETA}.log 2>&1 &
    
    # Store PID
    PID=$!
    PIDS+=($PID)
    echo "Job started: PID=$PID"
    
    # Optional: Add small delay between job starts
    sleep 2
done

echo ""
echo "================================"
echo "All DPO training jobs started!"
echo "================================"
echo ""
echo "Monitoring jobs..."
echo ""

# Wait for all jobs and report completion
for i in "${!PIDS[@]}"; do
    PID=${PIDS[$i]}
    BETA=${BETAS[$i]}
    
    wait $PID 2>/dev/null
    EXIT_CODE=$?
    
    if [ $EXIT_CODE -eq 0 ]; then
        echo "✅ Completed: beta=$BETA (PID=$PID)"
    else
        echo "❌ Failed: beta=$BETA (PID=$PID, exit code=$EXIT_CODE)"
        echo "   Check log: /tmp/dpo_beta${BETA}.log"
    fi
done

echo ""
echo "================================"
echo "All DPO training jobs complete!"
echo "================================"
echo ""
echo "Results saved to:"
echo "  - DeepDataMiningLearning/llm/outputs/nanolm/*/final_model (trained LoRA adapters)"
echo "  - DeepDataMiningLearning/llm/outputs/nanolm/*/logs/metrics.json (training curves)"
echo "  - DeepDataMiningLearning/llm/outputs/nanolm/*/samples_*.txt (before/after samples)"
echo ""
echo "Next: Analyze results and write report"
echo "  python3 PART3_ANALYSIS.py  # Still works for DPO too"
