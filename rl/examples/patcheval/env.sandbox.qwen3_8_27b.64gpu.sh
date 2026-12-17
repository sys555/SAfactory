#!/usr/bin/env bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# Reuse the validated PatchEval/Pi/Sandbox settings, then select the existing
# base 27B checkpoints and scale the exclusive PPO roles to the SWE-Smith
# 64-GPU layout.
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sandbox.qwen3_8_27b.32gpu.sh"

export AIEVOBOX_EXAMPLE_NAME=patcheval_qwen3_8_27b_ppo_64gpu_sandbox
export HF_CKPT_DIR="${PATCHEVAL_QWEN38_27B_BASE_HF_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"
export LOAD_DIR="${PATCHEVAL_QWEN38_27B_BASE_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron}"
export PPO_CRITIC_LOAD_DIR="${PATCHEVAL_PPO_CRITIC_LOAD_DIR:-${LOAD_DIR}}"
export MODEL_SCRIPT="${PATCHEVAL_QWEN38_27B_BASE_MODEL_SCRIPT:-/root/slime/scripts/models/qwen3.5-27B.sh}"
export TP_SIZE=4 PP_SIZE=2 CP_SIZE=1 EP_SIZE=1 ETP_SIZE=1
export SAVE_INTERVAL="${PATCHEVAL_27B_SAVE_INTERVAL:-60}"

# Keep validation pointed at the final run-local generated config after this
# wrapper selects the base 27B topology.
export SAFACTORY_EVAL_DATASET="${AIEVOBOX_AGENT_CONFIG}"
export PPO_VALIDATION_CONFIG="${AIEVOBOX_AGENT_CONFIG}"
export AIEVOBOX_EVAL_AGENT_CONFIG="${AIEVOBOX_AGENT_CONFIG}"
export AIEVOBOX_EVAL_AGENT_START_CONFIG="${AIEVOBOX_AGENT_START_CONFIG}"
export AIEVOBOX_EVAL_DB_ROOT="${PATCHEVAL_EVAL_DB_ROOT:-${LOG_ROOT}/eval-db}"

# 32 actor + 16 critic + 16 rollout = 64 GPUs. Trainer roles use TP=4/PP=2;
# rollout uses eight two-GPU engines.
export ACTOR_NUM_NODES=4 ACTOR_NUM_GPUS_PER_NODE=8
export CRITIC_NUM_NODES=2 CRITIC_NUM_GPUS_PER_NODE=8
export ROLLOUT_NUM_GPUS=16 ROLLOUT_NUM_GPUS_PER_ENGINE=2

export PPO_SCHEDULE_STAGE=patcheval-27b-base-tp4-pp2-64gpu-sandbox
export PPO_SCHEDULE_ACTOR_GPUS=32
export PPO_SCHEDULE_CRITIC_GPUS=16
export PPO_SCHEDULE_TRAIN_GPUS=48
export PPO_PHYSICAL_TRAIN_GPUS=48
export PPO_PHYSICAL_ROLLOUT_GPUS=16
export PPO_SCHEDULE_ROLLOUT_GPUS=16
export PPO_SCHEDULE_EXTERNAL_GPUS=0
export PPO_SCHEDULE_TOTAL_GPUS=64
export PPO_GPU_NODE_COUNT=8 PPO_GPUS_PER_NODE=8

export WANDB_GROUP="${PATCHEVAL_WANDB_GROUP:-${PPO_RUN_ID:-patcheval-qwen38-27b-base-tp4-pp2-64gpu-sandbox}}"
