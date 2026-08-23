#!/usr/bin/env bash
# Serve Qwen3.8-27B NVFP4 — candidate base model — on the DGX Spark.
#
# This is a DIFFERENT SHAPE from the 35B-A3B we run today: dense ~27B (hybrid
# Gated DeltaNet linear attention, 1-in-4 full-attention layers), not a 3B-active
# MoE. On a 273 GB/s box, dense decode reads all ~20 GB of weights per token, so
# expect a fraction of the A3B's 108-111 tok/s. Whether the capability gain is
# worth the speed is the question this script exists to answer — bench before
# pointing the real-server run at it.
#
# Checkpoint: unsloth NVFP4 (Unsloth Dynamic V3 mixed precision, MTP draft head
# in model_mtp.safetensors). No -Fast variant exists for this model as of
# 2026-08-15; no howtospark recipe yet either — flags below are carried over
# from the settled serve/qwen.sh config, not a published recipe.
set -euo pipefail

NAME=qwen38-npc
MODEL="${MODEL:-unsloth/Qwen3.8-27B-NVFP4}"

# config.json says Qwen3_5ForConditionalGeneration — the same architecture class
# as the 3.6 line (the Qwen3.8 day-0 blog: "reuses the Qwen 3.5 architecture").
# So the same nightly image that serves qwen.sh is the first thing to try; the
# cu129 images remain non-Blackwell dead-ends (see serve/qwen.sh header).
IMG="${IMG:-vllm/vllm-openai:nightly}"

# MTP speculative decoding — same rationale as serve/qwen.sh: target-verified,
# so accepted output equals greedy; NOT the ngram spec decode the box rule bans.
# Re-validate tool-call shape on THIS checkpoint before trusting it live.
MTP="${MTP:-3}"

EXTRA=()
[ "$MTP" != "0" ] && EXTRA+=(--speculative-config \
  "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")

# Emil is text-only; the checkpoint carries a vision tower he can't reach.
[ "${VISION:-0}" = "0" ] && EXTRA+=(--language-model-only)

# Only one GPU job fits on this box: take down the 35B-A3B server (and any
# previous instance of this one) before starting. Rollback is ./serve/qwen.sh.
docker rm -f qwen-npc "$NAME" 2>/dev/null || true

# max-model-len / kv-cache-memory-bytes: same reasoning as serve/qwen.sh (KV
# pinned by bytes). Utilization is 0.65, NOT qwen.sh's 0.85: vLLM refuses to
# start unless util*121.69 GiB is FREE at startup, and 0.85 (103 GiB) fails
# whenever the host holds ~20 GiB — it crash-looped 193 times on 2026-08-15
# before being cut. 0.65 is also the box rule, and a high static fraction can
# disable CUDA-graph capture on GB10 (~40% decode cost). Weights ~20 GB + the
# 8 GiB KV pin fit far under 0.65.
# Hybrid attention keeps KV per token small (full attention on 1-in-4 layers),
# so the 8 GiB pin is even roomier here.
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_DEEP_GEMM=0 \
  -e TORCHINDUCTOR_COMPILE_THREADS=2 -e MAX_JOBS=4 \
  "$IMG" \
  --model "$MODEL" --served-model-name emil-base qwen3.8-27b candidate \
  --max-model-len ${MAX_LEN:-65536} \
  --kv-cache-memory-bytes ${KV_BYTES:-8589934592} \
  --gpu-memory-utilization ${UTIL:-0.65} \
  --max-num-seqs ${MAX_NUM_SEQS:-8} --max-num-batched-tokens 8192 \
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
