#!/bin/bash

set -ex

export PYTHONUNBUFFERED=1
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:/root/Megatron-LM/:${PYTHONPATH:-}"
cd "${PROJECT_ROOT}"
source "${SCRIPT_DIR}/models/moonlight.sh"

MODEL_ROOT="${MODEL_ROOT:-/mnt/lustre/aoshen/models}"
DATA_ROOT="${DATA_ROOT:-/mnt/lustre/aoshen/datasets}"

RUN_ID="$(date +%Y%m%d-%H%M%S)"
LOG_DIR="${PROJECT_ROOT}/agent_run/results/moonlight-16b-fp8-${RUN_ID}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train.log"
echo "Logging to ${LOG_FILE}"

CKPT_ARGS=(
   --hf-checkpoint "${MODEL_ROOT}/Moonlight-16B-A3B-Instruct-FP8"
   --ref-load "${MODEL_ROOT}/Moonlight-16B-A3B-Instruct_torch_dist"
   --load "${MODEL_ROOT}/Moonlight-16B-A3B-Instruct_torch_dist"
   --save "${MODEL_ROOT}/Moonlight-16B-A3B-Instruct_vime_fp8"
   --save-interval 9999
)

ROLLOUT_ARGS=(
   --prompt-data "${DATA_ROOT}/dapo-math-17k/dapo-math-17k.jsonl"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type deepscaler
   --num-rollout 100
   --rollout-batch-size 4
   --n-samples-per-prompt 4
   --rollout-max-response-len 4096
   --rollout-temperature 1.0

   --global-batch-size 16
)

EVAL_ARGS=(
   --eval-interval 9999
   --eval-prompt-data aime "${DATA_ROOT}/aime-2024/aime-2024.jsonl"
   --n-samples-per-eval-prompt 4
   --eval-max-response-len 8192
   --eval-top-p 1
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 2
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 8192

   # fp8
   --transformer-impl transformer_engine
   --bf16
   --fp8-format e4m3
   --fp8-recipe blockwise
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28
   --use-tis
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98

   --optimizer-cpu-offload
   --overlap-cpu-optimizer-d2h-h2d
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   #--use-wandb
)

VLLM_ARGS=(
   --rollout-num-gpus-per-engine 2
   --vllm-gpu-memory-utilization 0.8
   --vllm-cudagraph-capture-sizes 1 2 4 8 $(seq 16 8 256)
   --vllm-enable-expert-parallel
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   # MLA: no --attention-backend flash
   --moe-token-dispatcher-type alltoall
)

TRAIN_ENV='{"PYTHONPATH":"'"${PYTHONPATH}"'","CUDA_DEVICE_MAX_CONNECTIONS":"1","NCCL_NVLS_ENABLE":"1","NVTE_FP8_BLOCK_SCALING_FP32_SCALES":"0","NCCL_TIMEOUT_MS":"36000000"}'

python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 4 \
   --colocate \
   --train-env-vars "${TRAIN_ENV}" \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${EVAL_ARGS[@]} \
   ${VLLM_ARGS[@]} \
   ${MISC_ARGS[@]} \
   2>&1 | tee "${LOG_FILE}"
