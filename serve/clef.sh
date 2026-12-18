#!/usr/bin/env bash
# Serve a Cloudflare Clef decision model on :11437 beside the vLLM brain.
#
# Memory (Clef 27B NVFP4): 20.2 GiB weights + CLEF_KV_BYTES (2 GiB) KV + activations/graphs
# ≈ 25-28 GB of the unified pool. The brain (qwen-npc, A3B with an 8 GiB KV cap) holds ~30 GB,
# so both fit with room to spare — but never start this while a second big GPU job runs (see CLAUDE.md).
#
#   serve/clef.sh          start (idempotent)
#   serve/clef.sh stop
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${CLEF_NAME:-${CLEF_CONTAINER_NAME:-clef}}"
PORT="${CLEF_PORT:-11437}"
MODEL="${CLEF_MODEL_DIR:-$HOME/models/clef-NVFP4}"
IMAGE="${CLEF_IMAGE:-vllm/vllm-openai:nightly}"
VLLM_CACHE="${CLEF_VLLM_CACHE:-$HOME/.cache/vllm}"
FLASHINFER_CACHE="${CLEF_FLASHINFER_CACHE:-$HOME/.cache/flashinfer}"

case "${1:-start}" in
stop) docker rm -f "$NAME" >/dev/null 2>&1 && echo "clef stopped" || echo "clef not running"; exit 0 ;;
start) ;;
*) echo "usage: $0 [start|stop]" >&2; exit 2 ;;
esac

if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "clef already serving on :$PORT"; exit 0
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$VLLM_CACHE" "$FLASHINFER_CACHE"

EXTRA_ENV=()
[ -n "${CLEF_MODEL_NAME:-}" ] && EXTRA_ENV+=(-e "CLEF_MODEL_NAME=$CLEF_MODEL_NAME")
[ -n "${CLEF_CUDAGRAPH_SIZES:-}" ] && EXTRA_ENV+=(-e "CLEF_CUDAGRAPH_SIZES=$CLEF_CUDAGRAPH_SIZES")
[ -n "${CLEF_COMPILE_MM:-}" ] && EXTRA_ENV+=(-e "CLEF_COMPILE_MM=$CLEF_COMPILE_MM")
[ -n "${CLEF_ENFORCE_EAGER:-}" ] && EXTRA_ENV+=(-e "CLEF_ENFORCE_EAGER=$CLEF_ENFORCE_EAGER")
[ -n "${CLEF_TIMING:-}" ] && EXTRA_ENV+=(-e "CLEF_TIMING=$CLEF_TIMING")
[ -n "${VLLM_USE_DEEP_GEMM:-}" ] && EXTRA_ENV+=(-e "VLLM_USE_DEEP_GEMM=$VLLM_USE_DEEP_GEMM")

# No --restart: a crash-looping 27B under unless-stopped is how the 2026-10-01 OOM got worse.
docker run -d --name "$NAME" --gpus all --ipc=host -p "127.0.0.1:$PORT:$PORT" \
  -e HF_HUB_OFFLINE=1 -e CLEF_PORT="$PORT" \
  -e CLEF_MAX_LEN="${CLEF_MAX_LEN:-8192}" -e CLEF_KV_BYTES="${CLEF_KV_BYTES:-2147483648}" \
  -e CLEF_UTIL="${CLEF_UTIL:-0.35}" -e CLEF_MAX_IMAGES="${CLEF_MAX_IMAGES:-3}" \
  -e CLEF_MM_CACHE_GB="${CLEF_MM_CACHE_GB:-0.5}" \
  "${EXTRA_ENV[@]}" \
  -v "$MODEL:/model:ro" \
  -v "$VLLM_CACHE:/root/.cache/vllm" \
  -v "$FLASHINFER_CACHE:/root/.cache/flashinfer" \
  -v "$REPO/serve/clef_vllm.py:/clef_vllm.py:ro" \
  -v "$REPO/serve/clef_server.py:/clef_server.py:ro" \
  --entrypoint python3 "$IMAGE" /clef_server.py >/dev/null

echo "clef starting (docker logs -f $NAME); waiting for /health…"
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "clef serving on :$PORT"; exit 0; fi
  docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -q true || { echo "clef container died" >&2; docker logs --tail 40 "$NAME" >&2; exit 1; }
  sleep 5
done
echo "clef not healthy after 10 min" >&2; exit 1
