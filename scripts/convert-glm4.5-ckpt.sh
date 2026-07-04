#!/bin/bash
# Convert GLM-4.5-Air BF16 HF checkpoint to torch_dist format.
# Single node (tray18), 4 GPUs, TP=4, EP=4.
#
# Usage: run inside the vime container on tray18:
#   bash scripts/convert-glm4.5-ckpt.sh

set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/glm4.5-106B-A12B.sh"

MODEL_ROOT="${MODEL_ROOT:-/mnt/weka/models}"

HF_CKPT="${MODEL_ROOT}/GLM-4.5-Air"
SAVE_DIR="${MODEL_ROOT}/GLM-4.5-Air_torch_dist"

if [ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" ]; then
  echo "Checkpoint already converted at ${SAVE_DIR}"
  exit 0
fi

PYTHONPATH="${PROJECT_ROOT}:/root/Megatron-LM/" \
torchrun \
  --nproc-per-node 4 \
  --nnodes 1 \
  --master-addr 127.0.0.1 \
  --master-port 23456 \
  --node-rank 0 \
  "${PROJECT_ROOT}/tools/convert_hf_to_torch_dist.py" \
  ${MODEL_ARGS[@]} \
  --tensor-model-parallel-size 1 \
  --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --hf-checkpoint "${HF_CKPT}" \
  --save "${SAVE_DIR}" \
  --bf16
