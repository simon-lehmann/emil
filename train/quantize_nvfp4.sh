#!/usr/bin/env bash
# quantize_nvfp4.sh — NVFP4-quantize the emil base/merged model on the DGX Spark, in a proven
# arm64 cu130 image (no native pip on this box). ONE GPU job at a time: refuses to run
# while any GPU container is up. MC servers (CPU-only) are fine to leave running.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${QUANT_IMAGE:-emil-train}"
OUT_NAME="${OUT_NAME:-nemotron-nvfp4}"
HF_CACHE_HOST="${HF_CACHE:-${HOME}/.cache/huggingface}"

# preflight: no GPU jobs (same rule as sft_lora.sh — teardown is the human's call)
for n in $(docker ps --format '{{.Names}}'); do
  if docker inspect --format '{{json .HostConfig.DeviceRequests}}' "$n" | grep -q gpu; then
    echo "REFUSING: GPU container '$n' is running — tear it down first." >&2
    exit 1
  fi
done

echo "[quant] image=$IMAGE out=$HF_CACHE_HOST/$OUT_NAME"
docker run --rm --gpus all --ipc=host \
  -v "$HF_CACHE_HOST":/root/.cache/huggingface \
  -v "$REPO_ROOT/train":/work \
  -v "$REPO_ROOT/train/data":/data \
  -v "$REPO_ROOT/data/mc":/mc:ro \
  -e MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}" \
  -e ADAPTER="${ADAPTER:+/root/.cache/huggingface/$ADAPTER}" \
  -e OUT_DIR="/root/.cache/huggingface/$OUT_NAME" \
  -e CALIB_TOOLS=/mc/tools_controls1.json \
  -e HF_HUB_OFFLINE=1 \
  ${QUANT_SCHEME:+-e QUANT_SCHEME="${QUANT_SCHEME}"} \
  ${QUANT_DEVICE_MAP:+-e QUANT_DEVICE_MAP="${QUANT_DEVICE_MAP}"} \
  ${CALIB_SAMPLES:+-e CALIB_SAMPLES="${CALIB_SAMPLES}"} \
  ${CALIB_SEQ_LEN:+-e CALIB_SEQ_LEN="${CALIB_SEQ_LEN}"} \
  --entrypoint bash "$IMAGE" -c '
    set -e
    pip install --quiet llmcompressor peft 2>&1 | tail -1
    python3 /work/quantize_nvfp4.py
  '
echo "[quant] finished: $HF_CACHE_HOST/$OUT_NAME"
