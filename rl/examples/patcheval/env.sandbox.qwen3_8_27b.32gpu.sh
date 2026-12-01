#!/usr/bin/env bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# Start from the validated PatchEval Sandbox/Pi/PPO data path, then select the
# qgroups=8 checkpoint and pure TP=8 trainer topology used by the 27B runs.
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sandbox.qwen3_5_9b.32gpu.sh"

export AIEVOBOX_EXAMPLE_NAME=patcheval_qwen3_8_27b_ppo_32gpu_sandbox
export RL_MODEL=qwen3.8-27b
export HF_CKPT_DIR="${QWEN3_8_27B_CKPT_DIR:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/Qwen3.8-27B-qg8-hf}"
export LOAD_DIR="${QWEN3_8_27B_LOAD_DIR:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/Qwen3.8-27B-qg8-model-only}"
export MODEL_SCRIPT="${QWEN3_8_27B_MODEL_SCRIPT:-${REPO_ROOT}/rl/scripts/qwen3.5-27B-qg8.sh}"
export MODEL_ARGS_EXTRA="--use-distributed-optimizer"

# The actor and critic both start from the same base model. Slime replaces the
# critic LM head with a randomly initialized scalar value head for PPO.
export PPO_CRITIC_LOAD_DIR="${PATCHEVAL_PPO_CRITIC_LOAD_DIR:-${LOAD_DIR}}"

# 16 actor + 8 critic + 8 rollout = 32 GPUs. Both trainer roles use TP=8 so a
# converted external critic can later replace the base critic without changing
# the distributed topology.
export ACTOR_NUM_NODES=2 ACTOR_NUM_GPUS_PER_NODE=8
export CRITIC_NUM_NODES=1 CRITIC_NUM_GPUS_PER_NODE=8
export ROLLOUT_NUM_GPUS=8 ROLLOUT_NUM_GPUS_PER_ENGINE=2
export TP_SIZE=8 PP_SIZE=1 CP_SIZE=1 EP_SIZE=1 ETP_SIZE=1
export OPTIMIZER_CPU_OFFLOAD=true

export PPO_SCHEDULE_STAGE=patcheval-27b-tp8-32gpu-sandbox
export PPO_SCHEDULE_ACTOR_GPUS=16
export PPO_SCHEDULE_CRITIC_GPUS=8
export PPO_SCHEDULE_TRAIN_GPUS=24
export PPO_PHYSICAL_TRAIN_GPUS=24
export PPO_PHYSICAL_ROLLOUT_GPUS=8
export PPO_SCHEDULE_ROLLOUT_GPUS=8
export PPO_SCHEDULE_EXTERNAL_GPUS=0
export PPO_SCHEDULE_TOTAL_GPUS=32
export PPO_GPU_NODE_COUNT=4 PPO_GPUS_PER_NODE=8

export WANDB_GROUP="${PATCHEVAL_WANDB_GROUP:-${PPO_RUN_ID:-patcheval-qwen38-27b-tp8-32gpu-sandbox}}"
