#!/usr/bin/env bash

PPO_CAMPAIGN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
RUN_ID="${PPO_RUN_ID:-20261123-coding-agent-27b}"
OUTPUT_ROOT="${PPO_OUTPUT_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model/ppo-campaign-1123}"
DB_ROOT="${PPO_DB_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/db/ppo-campaign-1123}"
export CODING_PPO_SPLIT_MANIFEST="${CODING_PPO_SPLIT_MANIFEST:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/dataset/SWE-bench/SWE-smith/splits/internal-images-seed-20261125/split-manifest.json}"
export CODING_PPO_VALIDATION_CONFIG="${CODING_PPO_VALIDATION_CONFIG:-${PPO_CAMPAIGN_DIR}/../../../env/coding_agent/coding_agent_swe_smith.validation.rjob.yaml}"

# Collect 32 distinct tasks with one trajectory each, then consume the
# 32-trajectory rollout in one optimizer step of 32.
export CODING_AGENT_GROUP_SIZE="${CODING_PPO_GROUP_SIZE:-1}"
export CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE="${CODING_PPO_TASKS_PER_BATCH:-32}"
export CODING_AGENT_ROLLOUT_TRAJECTORIES="$((CODING_AGENT_GROUP_SIZE * CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE))"
export CODING_AGENT_GLOBAL_BATCH_SIZE="${CODING_PPO_TRAIN_BATCH_SIZE:-32}"
export NUM_STEPS_PER_ROLLOUT="${CODING_PPO_NUM_STEPS_PER_ROLLOUT:-1}"
export ROLLOUT_NUM_PROCESS="${CODING_PPO_CANDIDATE_POOL_SIZE:-108}"
export CODING_AGENT_ACTOR_NUM_NODES=4
export CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE=8
export CODING_AGENT_ROLLOUT_NUM_GPUS="${CODING_PPO_ROLLOUT_NUM_GPUS:-16}"
export CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE=2
# Dataset expansion is independent of Slime rollout rounds. Expanding once per
# rollout would create tens of millions of SQLite rows at startup.
export CODING_AGENT_EPOCH="${CODING_PPO_DATA_EPOCHS:-1}"
export CODING_AGENT_DB_URL="${CODING_PPO_DB_URL:-sqlite:///${DB_ROOT}/${RUN_ID}.db}"
export CODING_AGENT_SAVE_DIR="${CODING_PPO_ACTOR_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/actor}"
export CODING_AGENT_LOG_ROOT="${CODING_PPO_LOG_ROOT:-${PPO_CAMPAIGN_DIR}/../../../logs/${RUN_ID}}"

# shellcheck disable=SC1091
source "${PPO_CAMPAIGN_DIR}/../coding_agent/env.rjob.sh"

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_8_27b_ppo_96gpu"
export LOAD_DIR="${CODING_PPO_ACTOR_LOAD_DIR:-${QWEN3_8_27B_LOAD_DIR:-${LOAD_DIR}}}"
export SAVE_DIR="${CODING_AGENT_SAVE_DIR}"
export CRITIC_NUM_NODES=2
export CRITIC_NUM_GPUS_PER_NODE=8
export PPO_CRITIC_LOAD_DIR="${CODING_PPO_CRITIC_LOAD_DIR:-${LOAD_DIR}}"
export PPO_CRITIC_SAVE_DIR="${CODING_PPO_CRITIC_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/critic}"
export NUM_ROLLOUT="${CODING_PPO_NUM_ROLLOUT:-500}"
export SAFACTORY_RL_PATCHES="force_log_probs_recompute,pynvml_compat,exclusive_gpu_topology"
# Slime expresses checkpoint cadence in rollout rounds. Each rollout contains
# one optimizer step, so save once after every 60 optimizer steps.
export SAVE_INTERVAL="${CODING_PPO_SAVE_INTERVAL:-60}"
export WANDB_PROJECT="${CODING_PPO_WANDB_PROJECT:-ppo-campaign-1123}"
export WANDB_GROUP="${CODING_PPO_WANDB_GROUP:-${RUN_ID}}"

export PPO_SCHEDULE_STAGE="coding-agent-27b-$((48 + ROLLOUT_NUM_GPUS))gpu"
export PPO_SCHEDULE_ACTOR_GPUS=32
export PPO_SCHEDULE_CRITIC_GPUS=16
export PPO_SCHEDULE_TRAIN_GPUS=48
export PPO_PHYSICAL_TRAIN_GPUS=48
export PPO_PHYSICAL_ROLLOUT_GPUS="${ROLLOUT_NUM_GPUS}"
export PPO_GPU_NODE_COUNT="$((6 + ROLLOUT_NUM_GPUS / 8))"
export PPO_GPUS_PER_NODE=8
export PPO_SCHEDULE_ROLLOUT_GPUS="${ROLLOUT_NUM_GPUS}"
export PPO_SCHEDULE_EXTERNAL_GPUS=0
export PPO_SCHEDULE_TOTAL_GPUS="$((48 + ROLLOUT_NUM_GPUS))"
export PPO_DATASET_SPLIT_MANIFEST="${CODING_PPO_SPLIT_MANIFEST}"
export PPO_VALIDATION_CONFIG="${CODING_PPO_VALIDATION_CONFIG}"
export SAFACTORY_EVAL_EXCLUDE_DATASET="${CODING_PPO_EVAL_EXCLUDE_DATASET:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/dataset/SWE-bench/SWE-smith/splits/internal-images-seed-20261125/swe_smith.train.parquet}"
# Synchronous held-out SWE-Smith validation: pause rollout/training between
# optimizer rounds, evaluate 222 fixed held-out validation tasks, then resume.
export SAFACTORY_EVAL_INTERVAL="${CODING_PPO_EVAL_INTERVAL:-}"
export SAFACTORY_EVAL_NUM_TASKS="${CODING_PPO_EVAL_NUM_TASKS:-222}"
export AIEVOBOX_EVAL_POOL_SIZE="${CODING_PPO_EVAL_POOL_SIZE:-32}"

# shellcheck disable=SC1091
source "${PPO_CAMPAIGN_DIR}/common.sh"
export RL_OFF_BY_N="${CODING_PPO_OFF_BY_N:-3}"
configure_campaign_ppo

mkdir -p "${SAVE_DIR}" "${PPO_CRITIC_SAVE_DIR}" "${DB_ROOT}" "${WANDB_DIR}" "${LOG_ROOT}"

