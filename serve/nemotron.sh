#!/usr/bin/env bash
# Serve emil's base model — Nemotron 3 Nano 30B-A3B NVFP4 — on the DGX Spark.
# cu130-nightly image, pinned ctx + mem-util (unified memory!), OpenAI-compat on :8000.
# ~80 tok/s batch-1 decode on this box (Marlin backend).
set -euo pipefail

NAME=nemotron-npc
# Default: the official NVFP4 checkpoint. Each retrain cycle produces a fresh
# merged+quantized checkpoint (train/README.md) — serve it with
#   MODEL=/root/.cache/huggingface/<run>-nvfp4 ./serve/nemotron.sh
MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4}"
# Marlin is the proven low-batch NVFP4 path on sm_121 (CUTLASS FP4 historically
# NaN'd here; Marlin dequants FP4->BF16 which is free on a bandwidth-bound box).
# --moe-backend exists on newer vLLM only; MOE_BACKEND=auto to drop the flag.
MOE_BACKEND="${MOE_BACKEND:-marlin}"
EXTRA=()
[ "$MOE_BACKEND" != "auto" ] && EXTRA+=(--moe-backend "$MOE_BACKEND")
# NO_THINK=1: disable the think block via template kwargs. REQUIRED for npc-v6+
# merged checkpoints: they are trained on empty-think targets and never learned
# to CLOSE a think after content — with thinking on, tool calls land inside an
# unterminated <think> and the parser swallows them (0/6 bench, 2026-07-21).
# Leave unset for the untuned base (its quality rides on its reasoning).
[ "${NO_THINK:-0}" = "1" ] && EXTRA+=(--default-chat-template-kwargs '{"enable_thinking": false}')

docker rm -f "$NAME" 2>/dev/null || true

# KV cache: the NVFP4 checkpoint was CALIBRATED with fp8 KV (model card serves it
# that way), so fp8 here despite the box's general avoid-fp8-KV rule — A/B'd.
# NO speculative decoding (box rule: ngram spec decode corrupts tool calls).
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:cu130-nightly \
  --model "$MODEL" --served-model-name nemotron-nano candidate \
  --max-model-len 32768 --gpu-memory-utilization 0.5 \
  --kv-cache-dtype fp8 --mamba-ssm-cache-dtype float32 \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3 \
  "${EXTRA[@]}"

echo "waiting for server..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "container died:"; docker logs "$NAME" 2>&1 | tail -30; exit 1; }
  sleep 5
done
echo "ready: http://127.0.0.1:8000/v1 (model: nemotron-nano)"
