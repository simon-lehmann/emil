#!/usr/bin/env bash
# Serve Qwen3.6-35B-A3B NVFP4 — candidate base model — on the DGX Spark.
# Same shape as the Nemotron Nano we run today (MoE, ~3B active, hybrid linear
# attention), so the box math is unchanged; what it adds is an MTP draft head.
#
# Why this checkpoint (RedHatAI over nvidia/ and unsloth/): it is the only one of
# the three cached here that ships model_mtp.safetensors, and the MTP head is the
# entire speed argument for this model (67.9 -> 106.5 tok/s at k=3 in the
# community numbers). The nvidia/ build has no MTP tensors at all.
set -euo pipefail

NAME=qwen-npc
# Each retrain cycle produces a fresh merged+quantized checkpoint (train/README.md) —
# serve it with  MODEL=/root/.cache/huggingface/<run>-nvfp4 ./serve/qwen.sh
MODEL="${MODEL:-RedHatAI/Qwen3.6-35B-A3B-NVFP4}"

# MTP speculative decoding — OFF by default, deliberately.
# The box rule (emil-nvfp4-serving) is that ngram spec decode on cu130-nightly
# corrupts tool calls. MTP is a different mechanism (the checkpoint's own draft
# head, not an n-gram guess), so the rule does not automatically transfer — but
# it does not automatically clear either, and a corrupted tool call is exactly
# the failure this NPC cannot absorb. MTP=3 turns it on; the bench A/Bs tool-call
# validity with it on and off before it becomes a default.
MTP="${MTP:-0}"

# Marlin is the proven low-batch NVFP4 path on sm_121 (CUTLASS FP4 historically
# NaN'd here; Marlin dequants FP4->BF16, which is free on a bandwidth-bound box).
# The model card recommends flashinfer_cutlass instead — that recommendation is
# written for compute-rich parts, not for this one.
#
# MTP forces the default back to `auto`, and that is not a preference. The MTP
# head ships UNQUANTIZED (llm-compressor's save_mtp_tensors_to_checkpoint copies
# those tensors as-is; only the main model is NVFP4), --moe-backend is GLOBAL, and
# marlin is not a legal backend for an unquantized MoE:
#   ValueError: moe_backend='marlin' is not supported for unquantized MoE.
#               Expected one of ['triton','flashinfer_trtllm','flashinfer_cutlass','aiter']
# EngineCore dies on that during draft-model init and the container crash-loops
# (measured 2026-07-27: 9 restarts before the loop was cut). Under `auto` vLLM
# picks per-model — measured, it takes FLASHINFER_CUTLASS for the quantized main
# model and FlashInfer CUTLASS Unquantized for the draft. Pinning still works and
# still overrides this; pinning marlin WITH MTP is the combination that cannot.
#
# Measured on this box, no-think 512-token decode (2026-07-27, vLLM 0.19.2):
#   marlin,             no MTP  44.1 tok/s
#   flashinfer_cutlass, no MTP  42.3 tok/s
#   auto (=fi_cutlass), MTP=3   47.0 tok/s   45% draft acceptance, 2.35 tok/step
# marlin stays the no-MTP default on measurement, not just on prior box lore.
MOE_BACKEND="${MOE_BACKEND:-$([ "$MTP" != "0" ] && echo auto || echo marlin)}"

EXTRA=()
[ "$MOE_BACKEND" != "auto" ] && EXTRA+=(--moe-backend "$MOE_BACKEND")
[ "$MTP" != "0" ] && EXTRA+=(--speculative-config \
  "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":$MTP}")

# Emil is text-only. The checkpoint is Qwen3_5MoeForConditionalGeneration — it
# carries a vision tower (model_visual.safetensors) that would otherwise be
# loaded and take unified memory for a modality no tool on our surface can reach.
[ "${VISION:-0}" = "0" ] && EXTRA+=(--language-model-only)

docker rm -f "$NAME" 2>/dev/null || true

# KV cache dtype: bfloat16, NOT fp8. Nemotron's serve uses fp8 because that
# checkpoint was CALIBRATED with fp8 KV; this one's quantization_config records
# kv_cache_scheme: null, so there is no calibration to honour and the box's
# general avoid-fp8-KV rule applies unmodified.
# --mamba-ssm-cache-dtype: this is a hybrid model (full_attention_interval=4,
# the other 3-in-4 layers are linear attention with a recurrent state), so it
# takes the same float32 state-cache treatment as the Nemotron hybrid.
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:cu130-nightly \
  --model "$MODEL" --served-model-name emil-base qwen3.6-35b-a3b candidate \
  --max-model-len 32768 --gpu-memory-utilization 0.5 \
  --kv-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32 \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  "${EXTRA[@]}"

echo "waiting for server..."
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "container died:"; docker logs "$NAME" 2>&1 | tail -30; exit 1; }
  sleep 5
done
echo "ready: http://127.0.0.1:8000/v1 (model: emil-base)"
