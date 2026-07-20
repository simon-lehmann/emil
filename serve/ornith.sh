#!/usr/bin/env bash
# LEGACY (pre-2026-07-20 era): serves the retired Ornith-9B base — kept only to
# reproduce npc-v1..v5 checkpoints. The current base is serve/nemotron.sh.
# Serve Ornith-1.0-9B on the DGX Spark, per the dgx-spark runbook:
# cu130-nightly image, pinned ctx + mem-util (unified memory!), OpenAI-compat on :8000.
set -euo pipefail

NAME=ornith-npc
# Default: the npc-v5 LoRA merged into the base and NVFP4-quantized
# (train/quantize_nvfp4.sh with ADAPTER=...). Merged-then-quantized replaces the
# old runtime-LoRA setup: ~3x decode on this bandwidth-bound box, no per-token
# adapter overhead, and the quantizer calibrates on the weights we actually
# serve. Each retrain cycle produces a fresh merged checkpoint. Override for the
# raw base: MODEL=deepreinforce-ai/Ornith-1.0-9B ./serve/ornith.sh
MODEL="${MODEL:-/root/.cache/huggingface/ornith-9b-npc-v5-nvfp4}"
docker rm -f "$NAME" 2>/dev/null || true

# Served under both names so LLM_MODEL=npc-v5 and the ornith-9b default hit the
# same merged weights (the live bot once silently ran the raw base this way).
#
# NO speculative decoding: ngram spec decode on cu130-nightly (tested 2026-07-19)
# drops single tokens from tool-call output — missing '>' in the qwen3_xml
# function tag, missing argument values ('{"x": , "z": }') — breaking the
# tool-call parser on most turns. Same checkpoint is clean with it off.
# Upstream: vllm#39273 (ngram evolves the hybrid GDN/linear-attention state for
# drafted tokens with no rollback on rejection — Ornith is 24/32 linear-attn,
# so this hits us regardless of config) + vllm#40875 (prompt_lookup_min=2
# splices tokens from tool definitions; min=8 fixes that one only).
# ngram stays OFF for hybrid-attention models until #39273 is fixed.
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:cu130-nightly \
  --model "$MODEL" --served-model-name npc-v5 ornith-9b \
  --max-model-len 16384 --gpu-memory-utilization 0.4 \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3

echo "waiting for server..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do sleep 5; done
echo "ready: http://127.0.0.1:8000/v1 (model: ornith-9b)"
# Load a trained adapter at runtime:
#   curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \
#     -H 'Content-Type: application/json' \
#     -d '{"lora_name":"npc-v1","lora_path":"/root/.cache/huggingface/emil-lora-v1"}'
# then use LLM_MODEL=npc-v1 in the bot.
