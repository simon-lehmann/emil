#!/usr/bin/env bash
# sft_lora.sh — launch the emil LoRA SFT run in a DGX-Spark-correct container.
#
# Per the dgx-spark runbook:
#   * GB10 = aarch64 + Blackwell sm_121, CUDA 13 ONLY. Anything linked against CUDA 12
#     fails at import (libcudart.so.12 absent). Default image is emil-train
#     (train/Dockerfile): cu130-nightly + trainer deps + the compiled Mamba kernels the
#     base's remote code hard-requires. Build it once:
#         docker build -t emil-train -f train/Dockerfile train/
#     (The pip line below is a no-op re-install on emil-train; on a plain cu130-nightly
#     image it still makes non-Mamba models trainable.)
#   * 128 GB UNIFIED memory shared CPU+GPU, no separate VRAM, OOM-killer can take the box
#     down. This script REFUSES to start if any serving container (nemotron-npc, qwen-npc,
#     ...) or other GPU job is up — teardown is the human's call, never automated here.
#
# Static-verify: bash -n train/sft_lora.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${TRAIN_IMAGE:-emil-train}"
RUN_NAME="${RUN_NAME:-npc-$(date +%Y%m%d-%H%M%S)}"
MODEL="${MODEL:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"

# Host paths.
CKPT_DIR_HOST="${REPO_ROOT}/train/checkpoints/${RUN_NAME}"
DATA_DIR_HOST="${TRAIN_DATA_DIR:-${REPO_ROOT}/train/data}"
HF_CACHE_HOST="${HF_CACHE:-${HOME}/.cache/huggingface}"
# Adapter export lands in the HF cache; the merge/quantize steps (train/README.md)
# read it from there. In-container path mirrors the mount.
ADAPTER_NAME="emil-lora-${RUN_NAME}"

# ---------------------------------------------------------------------------------------
# PREFLIGHT — refuse to run alongside any GPU job (unified-memory OOM protection).
# ---------------------------------------------------------------------------------------
echo "preflight: checking for live GPU jobs..."

if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'nemotron-npc'; then
  echo "REFUSING: the serving container 'nemotron-npc' is running." >&2
  echo "  Training would share the 128 GB unified pool and risk an OOM box-crash." >&2
  echo "  Tear it down yourself first (human decision):  docker rm -f nemotron-npc" >&2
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
# Data check — on the file the trainer will ACTUALLY read. TRAIN_FILE is a container
# path; the repo is mounted at /workspace/emil, so map it back to the host to hash it.
# A TRAIN_FILE outside the repo mount can't be hashed (or read by the container) — refuse.
# ---------------------------------------------------------------------------------------
TRAIN_FILE_CONTAINER="${TRAIN_FILE:-/workspace/emil/train/data/train.jsonl}"
TRAIN_FILE_HOST="${TRAIN_FILE_CONTAINER/#\/workspace\/emil/${REPO_ROOT}}"
if [[ "${TRAIN_FILE_HOST}" == "${TRAIN_FILE_CONTAINER}" && -n "${TRAIN_FILE:-}" ]]; then
  echo "REFUSING: TRAIN_FILE=${TRAIN_FILE} is not under /workspace/emil (the repo mount)." >&2
  echo "  The container can only read the repo mount, and lineage needs to hash the file." >&2
  exit 1
fi
if [[ ! -f "${TRAIN_FILE_HOST}" ]]; then
  echo "ERROR: ${TRAIN_FILE_HOST} not found." >&2
  echo "  Build it first:  python3 train/build_dataset.py" >&2
  exit 1
fi

mkdir -p "${CKPT_DIR_HOST}"

# ---------------------------------------------------------------------------------------
# Dataset lineage. The run is stamped with the builder's MANIFEST.json so every
# checkpoint names the exact data it saw (the manifest's dataset_id is the join key the
# bench scoreboard uses). The gate hashes the ACTUAL training file (TRAIN_FILE included —
# stamping the full-dataset manifest onto a spike slice gave spike checkpoints ds-*
# lineage they weren't trained on):
#   * sha matches the manifest      -> stamp the manifest (the run really saw that data);
#   * TRAIN_FILE override, no match -> stamp an explicit override lineage (path + sha,
#                                      dataset_id null) — never the dataset manifest;
#   * default file, no match        -> someone edited/rebuilt the data after the manifest
#                                      was written; attribution would silently lie, so
#                                      hard REFUSE, same ethos as the tool-vocabulary gate.
# ---------------------------------------------------------------------------------------
MANIFEST="${DATA_DIR_HOST}/MANIFEST.json"
HAVE_SHA="$(sha256sum "${TRAIN_FILE_HOST}" | cut -d' ' -f1)"
WANT_SHA=""
if [[ -f "${MANIFEST}" ]]; then
  WANT_SHA="$(jq -r '.files.train.sha256' "${MANIFEST}")"
fi
if [[ -n "${WANT_SHA}" && "${WANT_SHA}" == "${HAVE_SHA}" ]]; then
  cp "${MANIFEST}" "${CKPT_DIR_HOST}/dataset_manifest.json"
  echo "dataset:  $(jq -r '.dataset_id' "${MANIFEST}") (manifest stamped into run dir)"
elif [[ -n "${TRAIN_FILE:-}" ]]; then
  jq -n --arg path "${TRAIN_FILE_CONTAINER}" --arg sha "${HAVE_SHA}" \
    '{dataset_id: null, train_file: $path, train_file_sha256: $sha,
      note: "TRAIN_FILE override does not match train/data/MANIFEST.json — this checkpoint was NOT trained on any built ds-* dataset; lineage is the file above."}' \
    > "${CKPT_DIR_HOST}/dataset_manifest.json"
  echo "dataset:  TRAIN_FILE override (${TRAIN_FILE_CONTAINER}) — no ds-* lineage;"
  echo "          override lineage (path + sha256) stamped into the run dir instead."
elif [[ -f "${MANIFEST}" ]]; then
  echo "REFUSING: ${MANIFEST} does not match train.jsonl (stale manifest)." >&2
  echo "  Rebuild the dataset:  python3 train/build_dataset.py" >&2
  exit 1
else
  echo "WARNING: ${MANIFEST} missing — this run will have NO dataset lineage." >&2
  echo "  Rebuild with train/build_dataset.py to get a manifest." >&2
fi

echo "run:      ${RUN_NAME}"
echo "image:    ${IMAGE}"
echo "model:    ${MODEL}"
echo "data:     ${DATA_DIR_HOST}"
echo "ckpts:    ${CKPT_DIR_HOST}"
echo "adapter:  ${HF_CACHE_HOST}/${ADAPTER_NAME}  (merge_lora.py input)"

# ---------------------------------------------------------------------------------------
# Launch. --ipc=host per the runbook. Entrypoint overridden to bash: the vllm image's
# default entrypoint is the API server. No --gpu-memory-utilization here (that is a vLLM
# knob, not a training one); training memory safety comes from bf16 + gradient
# checkpointing + batch_size=1 (see WHY in sft_lora.py) and from this being the ONLY GPU
# job (enforced above).
# ---------------------------------------------------------------------------------------
docker run --rm --name "emil-train-${RUN_NAME}" \
  --gpus all --ipc=host \
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
  -e PYTHONUNBUFFERED=1 \
  -e TRANSFORMERS_NO_ADVISORY_WARNINGS=1 \
  ${EPOCHS:+-e EPOCHS="${EPOCHS}"} \
  ${LEARNING_RATE:+-e LEARNING_RATE="${LEARNING_RATE}"} \
  ${GRAD_CHECKPOINT:+-e GRAD_CHECKPOINT="${GRAD_CHECKPOINT}"} \
  ${BATCH_SIZE:+-e BATCH_SIZE="${BATCH_SIZE}"} \
  ${GRAD_ACCUM:+-e GRAD_ACCUM="${GRAD_ACCUM}"} \
  ${LOAD_BEST:+-e LOAD_BEST="${LOAD_BEST}"} \
  ${RESUME:+-e RESUME="${RESUME}"} \
  -v "${REPO_ROOT}:/workspace/emil" \
  -v "${HF_CACHE_HOST}:/root/.cache/huggingface" \
  --entrypoint bash \
  "${IMAGE}" -lc "
    set -euo pipefail
    echo '--- installing trainer deps (pure-python; arm64 cu130 torch already present) ---'
    pip install --no-cache-dir --upgrade 'peft>=0.11' 'trl>=0.9' 'datasets>=2.19' 'accelerate>=0.30'
    if [ -n '${EXTRA_PIP:-}' ]; then
      echo '--- installing EXTRA_PIP deps (model-specific, e.g. mamba-ssm for Nemotron) ---'
      ${EXTRA_PIP:-}
    fi
    echo '--- torch/cuda sanity ---'
    python3 -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"avail\", torch.cuda.is_available())'
    echo '--- training ---'
    python3 /workspace/emil/train/sft_lora.py \
      --model '${MODEL}' \
      --train-file '${TRAIN_FILE:-/workspace/emil/train/data/train.jsonl}' \
      --val-file   '${VAL_FILE:-/workspace/emil/train/data/val.jsonl}' \
      --run-name '${RUN_NAME}' \
      --output-dir /workspace/emil/train/checkpoints/'${RUN_NAME}' \
      --adapter-export-dir /root/.cache/huggingface/'${ADAPTER_NAME}'
  "

echo ""
echo "done. adapter at: ${HF_CACHE_HOST}/${ADAPTER_NAME}"
echo "next (see train/README.md steps 4-6): merge -> quantize -> serve"
echo "  merge:    train/merge_lora.py --base ${MODEL} --adapter ${CKPT_DIR_HOST}/checkpoint-<N> --out .../\\${RUN_NAME}-merged"
echo "  quantize: QUANT_IMAGE=emil-train QUANT_SCHEME=NVFP4A16 MODEL=.../${RUN_NAME}-merged OUT_NAME=${RUN_NAME}-nvfp4 ./train/quantize_nvfp4.sh"
echo "  serve:    MODEL=/root/.cache/huggingface/${RUN_NAME}-nvfp4 ./serve/<base>.sh   # nemotron.sh | qwen.sh"
