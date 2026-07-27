#!/usr/bin/env bash
# Serve Nemotron 3 Nano 30B-A3B NVFP4 on the DGX Spark.
# cu130-nightly image, pinned ctx + mem-util (unified memory!), OpenAI-compat on :8000.
# ~80 tok/s batch-1 decode on this box (Marlin backend).
#
# `emil-base` is the alias the harness asks for by default, and every serve
# script in here answers to it — so which base the NPC runs on is decided by
# which of these scripts you started, not by an env var the caller has to
# remember to match. serve/qwen.sh is the Qwen3.6-35B-A3B candidate.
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
# NO_THINK=1: disable the think block via template kwargs. LEGACY ESCAPE HATCH
# ONLY — for serving the lobotomized v6/v7/v8 checkpoints (trained on
# empty-think targets, cannot close a think; see emil-empty-think-lobotomy).
# NEVER set this for the NPC's model (Simon 2026-07-24: thinking stays ON).
# The bot requests thinking explicitly per turn (plan=on, act=off — two-speed),
# so the server default must remain thinking-enabled. v9+ checkpoints are
# thinking-native (think-coverage gate in build_dataset.py + sft_lora tripwire).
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
  --model "$MODEL" --served-model-name emil-base nemotron-nano candidate \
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
echo "ready: http://127.0.0.1:8000/v1 (model: emil-base)"
