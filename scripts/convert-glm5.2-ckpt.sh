#!/bin/bash
# Convert GLM-5.2 bf16 HF checkpoint to torch_dist format.
# PP=8, EP=8 → needs world_size=64 (16 nodes × 4 GPUs).
# Each GPU holds 256/8=32 experts per PP stage — fits in 284 GiB.
#
# Usage: run this inside each node's vime-fleet container with NODE_RANK set.
#   NODE_RANK=0  bash scripts/convert-glm5.2-ckpt.sh  # tray02
#   NODE_RANK=1  bash scripts/convert-glm5.2-ckpt.sh  # tray03
#   ...
#   NODE_RANK=15 bash scripts/convert-glm5.2-ckpt.sh  # tray17

set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/glm5.2-744B-A40B.sh"

MODEL_ROOT="${MODEL_ROOT:-/mnt/weka/models}"
MASTER_ADDR="${MASTER_ADDR:-10.13.84.13}"
NODE_RANK="${NODE_RANK:-0}"

HF_CKPT="${MODEL_ROOT}/GLM-5.2"
SAVE_DIR="${MODEL_ROOT}/GLM-5.2_torch_dist_pp8"

if [ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" ]; then
  echo "Checkpoint already converted at ${SAVE_DIR}"
  exit 0
fi

PYTHONPATH="${PROJECT_ROOT}:/root/Megatron-LM/" \
torchrun \
  --nproc-per-node 4 \
  --nnodes 16 \
  --master-addr "${MASTER_ADDR}" \
  --master-port 23456 \
  --node-rank "${NODE_RANK}" \
  "${PROJECT_ROOT}/tools/convert_hf_to_torch_dist.py" \
  ${MODEL_ARGS[@]} \
  --hf-checkpoint "${HF_CKPT}" \
  --save "${SAVE_DIR}" \
  --pipeline-model-parallel-size 8 \
  --decoder-first-pipeline-num-layers 14 \
  --decoder-last-pipeline-num-layers 16 \
  --tensor-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --expert-model-parallel-size 8 \
  --allgather-cp
