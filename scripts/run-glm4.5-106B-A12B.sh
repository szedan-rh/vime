#!/bin/bash

# GLM-4.5-Air 106B-A12B debug run on tray18 (single node, 4 GPUs).
# Purpose: debug update_weights BF16→FP8 quantization path.
# Uses compressed-tensors FP8 checkpoint for vLLM inference.

set -ex

export PYTHONUNBUFFERED=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/models/glm4.5-106B-A12B.sh"

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MODEL_ROOT="${MODEL_ROOT:-/mnt/weka/models}"
DATA_ROOT="${DATA_ROOT:-/mnt/weka/aoshen/data/dapo-math-17k-hf}"
RUN_ID="$(date +%Y%m%d-%H%M%S)-$(cat /proc/sys/kernel/random/uuid | cut -d- -f1)"
LOG_DIR="${PROJECT_ROOT}/agent_run/results/glm45-debug-$(date +%Y%m%d)"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train-${RUN_ID}.log"

CKPT_ARGS=(
   --hf-checkpoint $MODEL_ROOT/GLM-4.5-Air-FP8
   --ref-load $MODEL_ROOT/GLM-4.5-Air_torch_dist
   --load $MODEL_ROOT/GLM-4.5-Air_torch_dist
   --save $MODEL_ROOT/GLM-4.5-Air_vime
   --save-interval 9999
)

ROLLOUT_ARGS=(
   --prompt-data $DATA_ROOT/dapo-math-17k.jsonl
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle

   --rm-type deepscaler

   --num-rollout 100
   --rollout-batch-size 2
   --n-samples-per-prompt 2
   --rollout-max-response-len 4096
   --rollout-temperature 1.0

   --global-batch-size 4
)

# TP=4, EP=4, PP=1, CP=1 on 4 GPUs (single node).
# EP=4: each GPU holds 128/4 = 32 experts.
# TP=4: dense layers sharded across 4 GPUs.
PERF_ARGS=(
   --tensor-model-parallel-size 4
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 4
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 16384
   --data-pad-size-multiplier 1024
   --log-probs-chunk-size 16384
)

GRPO_ARGS=(
   --advantage-estimator grpo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef 0.00
   --eps-clip 0.2
   --eps-clip-high 0.28

   --use-tis
   --tis-clip-low 0.5
   --tis-clip 2.0
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style constant
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.98
   --use-precision-aware-optimizer
)

WANDB_ARGS=(
   # --use-wandb
   # --wandb-project vime-dev
   # --wandb-group glm4.5-debug
)

VLLM_CONFIG_FILE="${SCRIPT_DIR}/vllm_glm45_106B_A12B.yaml"

VLLM_ARGS=(
   --rollout-num-gpus-per-engine 4
   --vllm-gpu-memory-utilization 0.80
   --vllm-max-model-len 8192
   --vllm-enable-expert-parallel
   --vllm-enable-ep-weight-filter
   --vllm-config "${VLLM_CONFIG_FILE}"
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash

   --moe-token-dispatcher-type alltoall
)

NO_PROXY_LIST="localhost,127.0.0.1,0.0.0.0,${MASTER_ADDR},10.0.0.0/8,100.64.0.0/10"
export no_proxy="${NO_PROXY_LIST}"
export NO_PROXY="${NO_PROXY_LIST}"

echo "Logging to ${LOG_FILE}"

PYTHONPATH="${PROJECT_ROOT}:/root/Megatron-LM/" \
python3 train.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 4 \
   --colocate \
   --no-check-for-nan-in-loss-and-grad \
   --update-weight-buffer-size $(( 1024 * 1024 * 512 )) \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${ROLLOUT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${GRPO_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${VLLM_ARGS[@]} \
   ${MISC_ARGS[@]} \
   2>&1 | tee "${LOG_FILE}"
