#!/usr/bin/env bash
# Serve Qwen3.6-35B-A3B NVFP4 — candidate base model — on the DGX Spark.
# Same shape as the Nemotron Nano we run today (MoE, ~3B active, hybrid linear
# attention), so the box math is unchanged; what it adds is an MTP draft head.
#
# MEASURED 2026-07-27, single-stream greedy decode, identical harness for both
# (recipe methodology: temp 0, 256 tok, ignore_eos, no-think, uuid-prefixed
# prompt, tokens counted from usage.completion_tokens, after 3 warmup requests):
#   Qwen3.6-35B-A3B-NVFP4-Fast, MTP=3   110.9 tok/s
#   Qwen3.6-35B-A3B-NVFP4-Fast, no MTP   71.6 tok/s
#   Nemotron 3 Nano 30B-A3B NVFP4        63.0 tok/s
# So this is ~1.76x the base we run today, and MTP is 1.55x of that gain.
# (serve/nemotron.sh's header says "~80 tok/s"; that number predates this
# harness and does not reproduce — 63.0 is the like-for-like figure.)
set -euo pipefail

NAME=qwen-npc
# Each retrain cycle produces a fresh merged+quantized checkpoint (train/README.md) —
# serve it with  MODEL=/root/.cache/huggingface/<run>-nvfp4 ./serve/qwen.sh
#
# Why the unsloth `-Fast` build and not RedHatAI/nvidia: it is MIXED precision
# (NVFP4 experts + FP8 attention/lm_head + BF16 embeddings) and it carries the
# MTP head inline in its 5 shards. The uniform-NVFP4 RedHatAI build measured
# 44.1 tok/s here — the checkpoint is most of the difference, not the tuning.
MODEL="${MODEL:-unsloth/Qwen3.6-35B-A3B-NVFP4-Fast}"

# The image is part of the recipe, not an incidental choice.
#  - vllm/vllm-openai:cu130-nightly (0.19.2) CANNOT LOAD this checkpoint:
#      ValueError: There is no module or parameter named 'lm_head.weight_scale'
#    It has no loader for a mixed-precision FP8 lm_head.
#  - vllm/vllm-openai:v0.24.0-aarch64-cu129 is the version the recipe pins, and
#    it is NOT Blackwell-capable — it loads, then dies on the first compute:
#      RuntimeError: cutlass_gemm_caller, .../cutlass_gemm_caller.cuh:61, Error Internal
#    Same dead-end as v0.22.1-cu129 (emil-nvfp4-serving). vLLM 0.24.0 on arm64
#    is published ONLY as cu129, so the recipe's exact pin is unreachable here.
# The fresh cu130 nightly is the one build that is both new enough to load the
# checkpoint and built for sm_121.
IMG="${IMG:-vllm/vllm-openai:nightly}"

# MTP speculative decoding — ON by default, on measurement.
# The box rule (emil-nvfp4-serving) is that NGRAM spec decode corrupts tool
# calls. MTP is a different mechanism (the checkpoint's own draft head, and the
# target model verifies every drafted token, so accepted output is identical to
# what greedy decoding would have produced). Validated here before defaulting on:
# tool-call validity is unchanged with MTP on, and measured draft acceptance is
# 80-84% / 3.4-3.5 tokens per step.
MTP="${MTP:-3}"

EXTRA=()
# method "mtp" — NOT "qwen3_5_mtp". The latter parses but is a different path.
[ "$MTP" != "0" ] && EXTRA+=(--speculative-config \
  "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")

# NO --moe-backend. Marlin is our default elsewhere and it is the WRONG call
# here: `auto` picks FLASHINFER_CUTLASS for this checkpoint and is faster, and
# marlin is not even a legal backend for the unquantized MTP draft head
#   ValueError: moe_backend='marlin' is not supported for unquantized MoE
# which crash-loops EngineCore under `--restart unless-stopped` (9 restarts,
# 23 GiB reloaded each round, before the loop was cut on 2026-07-27).
[ -n "${MOE_BACKEND:-}" ] && EXTRA+=(--moe-backend "$MOE_BACKEND")

# Emil is text-only. The checkpoint is Qwen3_5MoeForConditionalGeneration — it
# carries a vision tower (333 visual tensors) that would otherwise be loaded and
# take unified memory for a modality no tool on our surface can reach.
[ "${VISION:-0}" = "0" ] && EXTRA+=(--language-model-only)

docker rm -f "$NAME" 2>/dev/null || true

# --max-model-len is 65536, not the 32768 every other serve script pins, and that
# is a correctness fix rather than a luxury. The harness sizes its window with a
# fixed 4-chars-per-token estimate (lc-core char_estimate), which is
# TOKENIZER-BLIND — so its meaning moves when the base model does. Measured on
# Emil's own live content, Qwen3.6 runs ~2.6-3.4 chars/token (tool results 2.64,
# call args 2.60, reasoning 3.41), against the assumed 4.00. Result: live.sh
# trims to an "18000 estimate" window and actually ships ~26.6k real tokens,
# which plus 6144 output cleared 32768 and 400'd every turn in a hard retry loop
# (2026-07-27 20:43-20:49, ep-1785181677).
# Raising the ceiling is the robust fix because it does not require re-deriving a
# chars-per-token constant for every base we try. It is also nearly free: KV is
# pinned by BYTES below, and 8 GiB buys 375,246 tokens, so the old 32768 pin was
# using 8.7% of the cache. At 65536 there is still ~5.7x concurrency headroom.
#
# --kv-cache-memory-bytes pins KV directly, which is why --gpu-memory-utilization
# can sit at the recipe's 0.85 without violating the box's unified-memory rule:
# the utilization figure is a profiling ceiling, not an allocation, and the real
# footprint is ~23 GiB weights + this pin. The old util-0.5 config let vLLM size
# KV itself and it took 34.9 GiB for a single-agent workload.
# KV dtype is left at auto (bf16): this checkpoint's quantization_config records
# no kv_cache_scheme, so there is no fp8 calibration to honour and the box's
# general avoid-fp8-KV rule applies.
docker run -d --name "$NAME" --restart unless-stopped \
  --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_USE_DEEP_GEMM=0 \
  -e TORCHINDUCTOR_COMPILE_THREADS=2 -e MAX_JOBS=4 \
  "$IMG" \
  --model "$MODEL" --served-model-name emil-base qwen3.6-35b-a3b candidate \
  --max-model-len ${MAX_LEN:-65536} \
  --kv-cache-memory-bytes ${KV_BYTES:-8589934592} \
  --gpu-memory-utilization "${UTIL:-0.85}" \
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
