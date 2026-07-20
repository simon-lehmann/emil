#!/usr/bin/env bash
# Serve Gemma-4-26B-A4B-NVFP4 on the DGX Spark — evaluated alternate base
# (kept for its vision option; ~30 tok/s here, so Nemotron won the 2026-07 bake-off).
# cu130-nightly image, pinned ctx + mem-util (unified memory!), OpenAI-compat on :8000.
set -euo pipefail

NAME=gemma-npc
MODEL="${MODEL:-nvidia/Gemma-4-26B-A4B-NVFP4}"
# Marlin MoE backend is REQUIRED on sm_121 per the 52 tok/s DGX Spark writeup
# (native CUTLASS FP4 NaN'd there). MOE_BACKEND=auto to drop the flag.
MOE_BACKEND="${MOE_BACKEND:-marlin}"
EXTRA=()
[ "$MOE_BACKEND" != "auto" ] && EXTRA+=(--moe-backend "$MOE_BACKEND")

docker rm -f "$NAME" 2>/dev/null || true

# NO speculative decoding (box rule; Gemma MTP claims exist but same risk class).
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:cu130-nightly \
  --model "$MODEL" --served-model-name gemma-26b-a4b candidate \
  --trust-remote-code \
  --max-model-len 16384 --gpu-memory-utilization 0.5 \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  "${EXTRA[@]}"

echo "waiting for server..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "container died:"; docker logs "$NAME" 2>&1 | tail -30; exit 1; }
  sleep 5
done
echo "ready: http://127.0.0.1:8000/v1 (model: gemma-26b-a4b)"
