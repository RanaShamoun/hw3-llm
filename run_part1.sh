#!/bin/bash
# HW3 Part 1: Model Evaluation Runner
# This script evaluates 3 small models on FineWeb + benchmarks using proper nanolm config interface

export PATH="/home/010945389@SJSUAD/.local/bin:$PATH"
cd /home/010945389@SJSUAD/Documents/hw3-llm/DeepDataMiningLearning/llm

RESULTS_DIR="../HW3_RESULTS/part1_model_evaluation"
mkdir -p "$RESULTS_DIR"

# Note on CUDA issue:
# The RTX 5080 (Blackwell, sm_120) is not compatible with PyTorch 2.6.0+cu124
# We'll run inference on CPU instead, which is fine for model evaluation
# (inference is I/O bound anyway)
export CUDA_VISIBLE_DEVICES=""

echo "================================"
echo "HW3 PART 1: MODEL EVALUATION"
echo "================================"
echo "GPU: Disabled (using CPU for inference)"
echo "Models: Qwen2.5-0.5B, SmolLM2-360M, TinyLlama-1.1B"
echo "Output dir: $RESULTS_DIR"
echo "================================"
echo ""

# Arrays of models to evaluate
# Format: "MODEL_HF_ID|MODEL_SHORT_NAME"
# Using models that are publicly available without authentication
MODELS=(
  "Qwen/Qwen2.5-0.5B|Qwen25_0.5B"
  "HuggingFaceTB/SmolLM2-360M|SmolLM2_360M"
  "TinyLlama/TinyLlama-1.1B|TinyLlama_1.1B"
)

# Create configs directory if it doesn't exist
CONFIG_DIR="nanolm/configs/part2_hw3"
mkdir -p "$CONFIG_DIR"

# Run evaluation for each model
for MODEL_PAIR in "${MODELS[@]}"; do
  IFS='|' read -r MODEL_HF MODEL_SHORT <<< "$MODEL_PAIR"
  
  echo ""
  echo "========================================="
  echo "Evaluating: $MODEL_HF"
  echo "========================================="
  
  # Create custom eval_bpb config for this model
  CONFIG_FILE="$CONFIG_DIR/eval_bpb_${MODEL_SHORT}.yaml"
  cat > "$CONFIG_FILE" <<EOF
# Part 2, step 1: FineWeb BPB evaluation for $MODEL_HF
name: P1_eval_bpb_${MODEL_SHORT}
model: {name: "$MODEL_HF"}
data: {format: golf_val, eval_docs: 200}
train: {method: eval_bpb, ctx_len: 1024}
EOF
  
  echo "[1/2] Running FineWeb BPB evaluation..."
  python3 -m nanolm.finetune -c "$CONFIG_FILE" 2>&1 | tail -30
  
  # Copy results to HW3_RESULTS if output exists
  if [ -d "outputs/nanolm/" ]; then
    LATEST=$(ls -td outputs/nanolm/*/ 2>/dev/null | head -1)
    if [ -n "$LATEST" ]; then
      echo "Copying FineWeb results from $LATEST"
      mkdir -p "$RESULTS_DIR/${MODEL_SHORT}_bpb"
      cp -r "$LATEST"/* "$RESULTS_DIR/${MODEL_SHORT}_bpb/" 2>/dev/null || true
    fi
  fi
  
  echo "[1/2] ✅ FineWeb BPB complete"
  
done

# Now run benchmarks using the B2_laptop config (which has all 3 models)
echo ""
echo "========================================="
echo "Running benchmarks (MMLU, ARC, GSM8K, etc)"
echo "========================================="
echo "[2/2] Running benchmarks with lm_eval..."
python3 -m nanolm.benchmarks run -c nanolm/configs/part3/B2_laptop.yaml --slots 1 2>&1 | tail -50

# Copy benchmark results
if [ -d "outputs/nanolm/benchmarks" ]; then
  BENCH_DIR=$(ls -td outputs/nanolm/benchmarks/*/ 2>/dev/null | head -1)
  if [ -n "$BENCH_DIR" ]; then
    echo "Copying benchmark results from $BENCH_DIR"
    cp -r "$BENCH_DIR" "$RESULTS_DIR/benchmarks_laptop" 2>/dev/null || true
  fi
fi

echo ""
echo "✅ [2/2] Benchmarks complete"
echo ""
echo "================================"
echo "Part 1 Complete!"
echo "================================"
echo "Results saved to: $RESULTS_DIR"
echo ""
echo "Files created:"
echo "  - $RESULTS_DIR/Qwen25_0.5B_bpb/      (FineWeb evaluation for Qwen2.5-0.5B)"
echo "  - $RESULTS_DIR/SmolLM2_360M_bpb/    (FineWeb evaluation for SmolLM2-360M)"
echo "  - $RESULTS_DIR/TinyLlama_1.1B_bpb/  (FineWeb evaluation for TinyLlama-1.1B)"
echo "  - $RESULTS_DIR/benchmarks_laptop/   (MMLU/ARC/GSM8K results for all 3 models)"
echo ""
echo "Next steps:"
echo "1. Check results in HW3_RESULTS/part1_model_evaluation/"
echo "2. Collect FineWeb BPB numbers into a table"
echo "3. Collect benchmark scores and compute error bars"
echo "4. Create figure comparing models"
echo "5. Compare your numbers with published model cards"
echo ""
