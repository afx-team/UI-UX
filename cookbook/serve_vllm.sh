#!/bin/bash
# Start vLLM server for UI-UX model

MODEL_NAME="${1:-UI-UX/UI-UX-4B}"
PORT="${2:-8000}"

echo "Starting vLLM server for UI-UX model: $MODEL_NAME"
echo "Server will be available at http://localhost:$PORT"
echo ""

vllm serve "$MODEL_NAME" \
    --port "$PORT" \
    --max-model-len 16384 \
    --dtype bfloat16 \
    --enable-reasoning \
    --reasoning-parser deepseek_r1 \
    --tensor-parallel-size 1

# For multi-GPU deployment, change tensor-parallel-size:
# --tensor-parallel-size 2  # for 2 GPUs
# --tensor-parallel-size 4  # for 4 GPUs
