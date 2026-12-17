#!/usr/bin/env bash

PATCH_EXTERNAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
export PATCHEVAL_SANDBOX_POOL_SIZE="${PATCHEVAL_SANDBOX_POOL_SIZE:-128}"
export PATCHEVAL_SANDBOX_MAX_WORKERS="${PATCHEVAL_SANDBOX_MAX_WORKERS:-${PATCHEVAL_SANDBOX_POOL_SIZE}}"
export PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY=3
# Preserve the original base actor, TP=4/PP=2, Pi, and Sandbox settings.
# shellcheck disable=SC1091
source "${PATCH_EXTERNAL_DIR}/env.sandbox.qwen3_8_27b.64gpu.sh" || { return 1 2>/dev/null || exit 1; }

# An empty interval omits all native Slime evaluation arguments.
export SAFACTORY_EVAL_INTERVAL=""
export SAFACTORY_SKIP_EVAL_BEFORE_TRAIN=true

export RL_OFF_BY_N=3

export PPO_MEGATRON_ROLE_TEMPLATE="${PPO_MEGATRON_ROLE_TEMPLATE:-${PATCH_EXTERNAL_DIR}/megatron_ppo.external_critic.yaml}"
export PPO_CRITIC_LOAD_DIR="${PATCHEVAL_PPO_CRITIC_LOAD_DIR:-${PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/Qwen3.8-27B-liuyicong-critic-qg4-native-v2}}"
export AIEVOBOX_EXAMPLE_NAME=patcheval_qwen3_8_27b_external_critic_ppo_32gpu_sandbox

# 8 actor (DP=1) + 8 critic (DP=1) + 16 rollout = 32 exclusive GPUs.
export ACTOR_NUM_NODES=1 ACTOR_NUM_GPUS_PER_NODE=8
export CRITIC_NUM_NODES=1 CRITIC_NUM_GPUS_PER_NODE=8
export ROLLOUT_NUM_GPUS=16 ROLLOUT_NUM_GPUS_PER_ENGINE=2
export TP_SIZE=4 PP_SIZE=2 CP_SIZE=1
export OPTIMIZER_CPU_OFFLOAD=true
export ROLLOUT_NUM_PROCESS="${PATCHEVAL_SANDBOX_POOL_SIZE}"
export NUM_ROLLOUT="${PATCHEVAL_NUM_ROLLOUT:-300}"
export SAVE_INTERVAL="${PATCHEVAL_27B_SAVE_INTERVAL:-60}"

export PPO_SCHEDULE_STAGE=patcheval-27b-external-critic-tp4-pp2-32gpu-sandbox
export PPO_SCHEDULE_ACTOR_GPUS=8 PPO_SCHEDULE_CRITIC_GPUS=8
export PPO_SCHEDULE_TRAIN_GPUS=16 PPO_PHYSICAL_TRAIN_GPUS=16
export PPO_SCHEDULE_ROLLOUT_GPUS=16 PPO_PHYSICAL_ROLLOUT_GPUS=16
export PPO_SCHEDULE_EXTERNAL_GPUS=0 PPO_SCHEDULE_TOTAL_GPUS=32
export PPO_GPU_NODE_COUNT=4 PPO_GPUS_PER_NODE=8
