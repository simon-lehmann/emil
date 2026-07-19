#!/usr/bin/env bash
# sft_lora.sh — launch the emil LoRA SFT run in a DGX-Spark-correct container.
#
# Per the dgx-spark runbook:
#   * GB10 = aarch64 + Blackwell sm_121, CUDA 13 ONLY. Anything linked against CUDA 12
#     fails at import (libcudart.so.12 absent). We therefore run inside an arm64 cu130
#     image. We reuse vllm/vllm-openai:cu130-nightly — the runbook's PROVEN-good image on
#     this box — because it already ships torch cu130 + transformers built for sm_121, so
#     we sidestep the "no native pip install" dead-end (Triton's libcuda.so.1 link fails
#     on ARM/Tegra). We only pip-add pure-Python trainer deps (peft/trl/datasets/
#     accelerate) on top; those don't JIT-compile CUDA and install cleanly on arm64.
#     FORMAT-VERIFY: confirm peft+accelerate+datasets pip-install cleanly into this image
#     on a first real run (no cu12 transitive wheels sneak in).
#   * 128 GB UNIFIED memory shared CPU+GPU, no separate VRAM, OOM-killer can take the box
#     down. This script REFUSES to start if the serving container (ornith-npc) or any
#     other GPU job is up — teardown is the human's call, never automated here.
#
# Static-verify: bash -n train/sft_lora.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${TRAIN_IMAGE:-vllm/vllm-openai:cu130-nightly}"
RUN_NAME="${RUN_NAME:-npc-$(date +%Y%m%d-%H%M%S)}"
MODEL="${MODEL:-deepreinforce-ai/Ornith-1.0-9B}"

# Host paths.
CKPT_DIR_HOST="${REPO_ROOT}/train/checkpoints/${RUN_NAME}"
DATA_DIR_HOST="${TRAIN_DATA_DIR:-${REPO_ROOT}/train/data}"
HF_CACHE_HOST="${HF_CACHE:-${HOME}/.cache/huggingface}"
# Adapter export lands in the HF cache so serve/ornith.sh (which mounts ~/.cache/
# huggingface) can hot-swap it. In-container path mirrors the mount.
ADAPTER_NAME="emil-lora-${RUN_NAME}"

# ---------------------------------------------------------------------------------------
# PREFLIGHT — refuse to run alongside any GPU job (unified-memory OOM protection).
# ---------------------------------------------------------------------------------------
echo "preflight: checking for live GPU jobs..."

if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'ornith-npc'; then
  echo "REFUSING: the serving container 'ornith-npc' is running." >&2
  echo "  Training would share the 128 GB unified pool and risk an OOM box-crash." >&2
  echo "  Tear it down yourself first (human decision):  docker rm -f ornith-npc" >&2
  exit 1
fi

# Any other container started with a GPU reservation.
# NOTE: plain `docker inspect | grep '"Capabilities": [[.*gpu'` NEVER matches — inspect
# pretty-prints the Capabilities array across multiple lines, so the pattern spans a line
# break. Use the single-line JSON form of HostConfig.DeviceRequests instead (a --gpus
# container renders [{"...","Capabilities":[["gpu"]],...}]; a CPU-only container renders
# null). Verified read-only against the running ornith-npc container: this fires on it and
# stays silent on the CPU-only mc-training / minecraft containers.
GPU_CONTAINERS="$(docker ps --format '{{.Names}}' 2>/dev/null | while read -r n; do
  if docker inspect --format '{{json .HostConfig.DeviceRequests}}' "$n" 2>/dev/null | grep -q 'gpu'; then
    echo "$n"
  fi
done || true)"
if [[ -n "${GPU_CONTAINERS}" ]]; then
  echo "REFUSING: other GPU container(s) are running:" >&2
  echo "${GPU_CONTAINERS}" | sed 's/^/  - /' >&2
  echo "  Co-located GPU jobs OOM-kill each other (exit 137). Tear them down first." >&2
  exit 1
fi

# Any process already holding the GPU (host-side vLLM, a stray python, etc).
if command -v nvidia-smi >/dev/null 2>&1; then
  APPS="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)"
  if [[ -n "${APPS//[[:space:]]/}" ]]; then
    echo "REFUSING: a process is already using the GPU:" >&2
    echo "${APPS}" | sed 's/^/  - /' >&2
    echo "  Free the GPU before training (human decision)." >&2
    exit 1
  fi
fi

echo "preflight OK: no GPU jobs detected."

# ---------------------------------------------------------------------------------------
# Data check.
# ---------------------------------------------------------------------------------------
if [[ ! -f "${DATA_DIR_HOST}/train.jsonl" ]]; then
  echo "ERROR: ${DATA_DIR_HOST}/train.jsonl not found." >&2
  echo "  Build it first:  python3 train/build_dataset.py" >&2
  exit 1
fi

mkdir -p "${CKPT_DIR_HOST}"

echo "run:      ${RUN_NAME}"
echo "image:    ${IMAGE}"
echo "model:    ${MODEL}"
echo "data:     ${DATA_DIR_HOST}"
echo "ckpts:    ${CKPT_DIR_HOST}"
echo "adapter:  ${HF_CACHE_HOST}/${ADAPTER_NAME}  (vLLM hot-swap target)"

# ---------------------------------------------------------------------------------------
# Launch. --ipc=host per the runbook. Entrypoint overridden to bash: the vllm image's
# default entrypoint is the API server. No --gpu-memory-utilization here (that is a vLLM
# knob, not a training one); training memory safety comes from bf16 + gradient
# checkpointing + batch_size=1 (see WHY in sft_lora.py) and from this being the ONLY GPU
# job (enforced above).
# ---------------------------------------------------------------------------------------
docker run --rm --name "emil-train-${RUN_NAME}" \
  --gpus all --ipc=host \
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
  -e PYTHONUNBUFFERED=1 \
  -e TRANSFORMERS_NO_ADVISORY_WARNINGS=1 \
  ${EPOCHS:+-e EPOCHS="${EPOCHS}"} \
  ${LEARNING_RATE:+-e LEARNING_RATE="${LEARNING_RATE}"} \
  ${GRAD_CHECKPOINT:+-e GRAD_CHECKPOINT="${GRAD_CHECKPOINT}"} \
  ${BATCH_SIZE:+-e BATCH_SIZE="${BATCH_SIZE}"} \
  ${GRAD_ACCUM:+-e GRAD_ACCUM="${GRAD_ACCUM}"} \
  -v "${REPO_ROOT}:/workspace/emil" \
  -v "${HF_CACHE_HOST}:/root/.cache/huggingface" \
  --entrypoint bash \
  "${IMAGE}" -lc "
    set -euo pipefail
    echo '--- installing trainer deps (pure-python; arm64 cu130 torch already present) ---'
    pip install --no-cache-dir --upgrade 'peft>=0.11' 'trl>=0.9' 'datasets>=2.19' 'accelerate>=0.30'
    echo '--- torch/cuda sanity ---'
    python3 -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"avail\", torch.cuda.is_available())'
    echo '--- training ---'
    python3 /workspace/emil/train/sft_lora.py \
      --model '${MODEL}' \
      --train-file /workspace/emil/train/data/train.jsonl \
      --val-file   /workspace/emil/train/data/val.jsonl \
      --run-name '${RUN_NAME}' \
      --output-dir /workspace/emil/train/checkpoints/'${RUN_NAME}' \
      --adapter-export-dir /root/.cache/huggingface/'${ADAPTER_NAME}'
  "

echo ""
echo "done. adapter at: ${HF_CACHE_HOST}/${ADAPTER_NAME}"
echo "re-serve with the adapter (after serve/ornith.sh is up):"
echo "  curl -X POST http://127.0.0.1:8000/v1/load_lora_adapter \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"lora_name\":\"${RUN_NAME}\",\"lora_path\":\"/root/.cache/huggingface/${ADAPTER_NAME}\"}'"
echo "then point the bot at it:  LLM_MODEL=${RUN_NAME}"
