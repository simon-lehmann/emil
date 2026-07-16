#!/usr/bin/env bash
# Serve Ornith-1.0-9B on the DGX Spark, per the dgx-spark runbook:
# cu130-nightly image, pinned ctx + mem-util (unified memory!), OpenAI-compat on :8000.
set -euo pipefail

NAME=ornith-npc
docker rm -f "$NAME" 2>/dev/null || true

docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=true \
  vllm/vllm-openai:cu130-nightly \
  --model deepreinforce-ai/Ornith-1.0-9B --served-model-name ornith-9b \
  --max-model-len 16384 --gpu-memory-utilization 0.4 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 \
  --enable-lora --max-lora-rank 32

echo "waiting for server..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 5; done
echo "ready: http://127.0.0.1:8000/v1 (model: ornith-9b)"
# Load a trained adapter at runtime:
#   curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
#     -H 'Content-Type: application/json' \
#     -d '{"lora_name":"npc-v1","lora_path":"/root/.cache/huggingface/craftnpc-lora-v1"}'
# then use LLM_MODEL=npc-v1 in the bot.
