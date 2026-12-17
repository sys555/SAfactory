#!/usr/bin/env bash
#
# Reshard Qwen3.6-35B-A3B Megatron checkpoint from PP=8 to TP=2/EP=4/PP=1.
#
# Run on a single training machine (8 GPUs). The existing PP=8 checkpoint
# is loaded (distcp auto-reshards) and re-saved in the training topology.
# Subsequent training loads skip resharding (~2-3 min instead of ~19 min).
#
# Usage:
#   bash rl/reshard_checkpoint.sh
#
# After it finishes, update env.rjob.qwen3_6_35b.sh:
#   LOAD_DIR=/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron_tp2ep4
#   REF_LOAD_DIR=/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron_tp2ep4
set -ex

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

# --- paths ---
HF_CKPT="${HF_CKPT:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/7da1103448ba36029c34ce1a9a741dfe93ee0c50}"
SRC_CKPT="${SRC_CKPT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron}"
DST_CKPT="${DST_CKPT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron_tp2ep4}"

SLIME_HOME="${SLIME_HOME:-/mnt/shared-storage-user/leishanzhe/repo/slime}"
MEGATRON_HOME="${MEGATRON_HOME:-/root/Megatron-LM}"

# --- model architecture (from qwen3.5-35B-A3B.sh) ---
source "${SLIME_HOME}/scripts/models/qwen3.5-35B-A3B.sh"

# --- target topology: TP=2, EP=4, PP=1 ---
export TP_SIZE=2
export EP_SIZE=4
export PP_SIZE=1
export CP_SIZE=1
export ETP_SIZE=1

export PYTHONPATH="${SLIME_HOME}:${MEGATRON_HOME}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONUNBUFFERED=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL

mkdir -p "${DST_CKPT}"

LOG_FILE="${LOG_FILE:-/tmp/reshard_$(date +%Y%m%d_%H%M%S).log}"
echo "=== Full log: ${LOG_FILE} ==="

torchrun --nproc_per_node=8 \
    "${REPO_ROOT}/rl/reshard_checkpoint.py" \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint "${HF_CKPT}" \
    --load "${SRC_CKPT}" \
    --save "${DST_CKPT}" \
    --tensor-model-parallel-size 2 \
    --expert-model-parallel-size 4 \
    --pipeline-model-parallel-size 1 \
    --expert-tensor-parallel-size 1 \
    --context-parallel-size 1 \
    --use-distributed-optimizer \
    --no-load-optim \
    --no-load-rng \
    --finetune \
    --bf16 2>&1 | tee "${LOG_FILE}"
