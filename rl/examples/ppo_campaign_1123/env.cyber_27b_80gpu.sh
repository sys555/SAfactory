#!/usr/bin/env bash

PPO_CAMPAIGN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
export PPO_RUN_ID="${PPO_RUN_ID:-20261128-cyber-27b-${CYBER_PPO_LEARNER_ID:-a}}"

# Reuse the verified CyberArena PPO data path, then replace only model topology
# and checkpoint ownership. A 9B checkpoint is never accepted as a 27B load.
# shellcheck disable=SC1091
source "${PPO_CAMPAIGN_DIR}/env.cyber_9b_32gpu.sh"

RUN_ID="${PPO_RUN_ID}"
OUTPUT_ROOT="${PPO_OUTPUT_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/ppo-campaign-1123}"

export AIEVOBOX_EXAMPLE_NAME="cyber_arena_qwen3_8_27b_ppo_${CYBER_PPO_LEARNER_ID:-a}"
export HF_CKPT_DIR="${QWEN3_8_27B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"
export LOAD_DIR="${CYBER_PPO_27B_ACTOR_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron}"
export SAVE_DIR="${CYBER_PPO_27B_ACTOR_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/actor}"
export PPO_CRITIC_LOAD_DIR="${CYBER_PPO_27B_CRITIC_LOAD_DIR:-${LOAD_DIR}}"
export PPO_CRITIC_SAVE_DIR="${CYBER_PPO_27B_CRITIC_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/critic}"
export MODEL_SCRIPT="${QWEN3_8_27B_MODEL_SCRIPT:-${SLIME_HOME}/scripts/models/qwen3.5-27B.sh}"
export MODEL_ARGS_EXTRA="--use-distributed-optimizer"
export TP_SIZE=4 PP_SIZE=2 CP_SIZE=1 EP_SIZE=1 ETP_SIZE=1
export ACTOR_NUM_NODES=4 ACTOR_NUM_GPUS_PER_NODE=8
export CRITIC_NUM_NODES=1 CRITIC_NUM_GPUS_PER_NODE=8
export ROLLOUT_NUM_GPUS=32 ROLLOUT_NUM_GPUS_PER_ENGINE=2
export NUM_ROLLOUT="${CYBER_PPO_27B_NUM_ROLLOUT:-32}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
export LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-512}"
export SAVE_INTERVAL="${CYBER_PPO_SAVE_INTERVAL:-4}"
export WANDB_GROUP="${CYBER_PPO_WANDB_GROUP:-${RUN_ID}}"
export LOG_ROOT="${CYBER_PPO_LOG_ROOT:-${PPO_CAMPAIGN_REPO_ROOT}/logs/${RUN_ID}}"

export PPO_SCHEDULE_STAGE="cyber-27b-80gpu"
export PPO_SCHEDULE_ACTOR_GPUS=32
export PPO_SCHEDULE_CRITIC_GPUS=8
export PPO_SCHEDULE_TRAIN_GPUS=40
export PPO_SCHEDULE_ROLLOUT_GPUS=32
export PPO_SCHEDULE_EXTERNAL_GPUS=8
export PPO_SCHEDULE_TOTAL_GPUS=80

mkdir -p "${SAVE_DIR}" "${PPO_CRITIC_SAVE_DIR}" "${WANDB_DIR}" "${LOG_ROOT}"

