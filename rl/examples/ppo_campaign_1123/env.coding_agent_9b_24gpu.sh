#!/usr/bin/env bash

PPO_CAMPAIGN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PPO_CAMPAIGN_REPO_ROOT="$(cd -- "${PPO_CAMPAIGN_DIR}/../../.." &>/dev/null && pwd)"
RUN_ID="${PPO_RUN_ID:-20261124-coding-agent-9b-smoke}"
OUTPUT_ROOT="${PPO_OUTPUT_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model/ppo-campaign-1123}"
DB_ROOT="${PPO_DB_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/db/ppo-campaign-1123}"
export PPO_DATA_MOUNT="${PPO_DATA_MOUNT:-/mnt/shared-storage-user/evobox-share}"
export CODING_PPO_SPLIT_MANIFEST="${CODING_PPO_SPLIT_MANIFEST:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/dataset/SWE-bench/SWE-smith/splits/internal-images-seed-20261125-with-bug-patch/split-manifest.json}"
export CODING_PPO_VALIDATION_CONFIG="${CODING_PPO_VALIDATION_CONFIG:-${PPO_CAMPAIGN_REPO_ROOT}/.codex_eval_20261209_swebench_verified_iter59_c16/runtime/agent.yaml}"

# Collect 32 distinct tasks with one trajectory each, then consume the
# 32-trajectory rollout in one optimizer step of 32.
export CODING_AGENT_GROUP_SIZE="${CODING_PPO_9B_GROUP_SIZE:-1}"
export CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE="${CODING_PPO_9B_TASKS_PER_BATCH:-32}"
export CODING_AGENT_ROLLOUT_TRAJECTORIES="$((CODING_AGENT_GROUP_SIZE * CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE))"
export CODING_AGENT_GLOBAL_BATCH_SIZE="${CODING_PPO_9B_TRAIN_BATCH_SIZE:-32}"
# Keep 48 distinct candidates in flight and consume the first 32 valid groups.
# This removes the per-step dependency on the slowest 16 environments without
# changing the optimizer batch definition.
export ROLLOUT_NUM_PROCESS="${CODING_PPO_9B_CANDIDATE_POOL_SIZE:-48}"
export NUM_STEPS_PER_ROLLOUT="${CODING_PPO_9B_NUM_STEPS_PER_ROLLOUT:-1}"
export CODING_AGENT_ACTOR_NUM_NODES=1
export CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE=8
export CODING_AGENT_ROLLOUT_NUM_GPUS="${CODING_PPO_9B_ROLLOUT_NUM_GPUS:-16}"
export CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE=1
# Dataset expansion is independent of Slime rollout rounds. The SWE-Smith
# train split already has enough distinct tasks for 500 x 32 trajectories;
# expanding it once per rollout would create millions of SQLite rows at startup.
export CODING_AGENT_EPOCH="${CODING_PPO_9B_DATA_EPOCHS:-1}"
export CODING_AGENT_DB_URL="${CODING_PPO_9B_DB_URL:-sqlite:///${DB_ROOT}/${RUN_ID}.db}"
export CODING_AGENT_SAVE_DIR="${CODING_PPO_9B_ACTOR_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/actor}"
export CODING_AGENT_LOG_ROOT="${CODING_PPO_9B_LOG_ROOT:-${PPO_CAMPAIGN_REPO_ROOT}/logs/${RUN_ID}}"

# shellcheck disable=SC1091
source "${PPO_CAMPAIGN_DIR}/../coding_agent/env.rjob.sh"

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_5_9b_ppo_smoke"
export RL_MODEL=qwen3.5-9b
export HF_CKPT_DIR="${QWEN3_5_9B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
export LOAD_DIR="${CODING_PPO_9B_ACTOR_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.5-9B_megatron}"
export SAVE_DIR="${CODING_AGENT_SAVE_DIR}"
export PPO_CRITIC_LOAD_DIR="${CODING_PPO_9B_CRITIC_LOAD_DIR:-${LOAD_DIR}}"
export PPO_CRITIC_SAVE_DIR="${CODING_PPO_9B_CRITIC_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/critic}"
export MODEL_SCRIPT="${QWEN3_5_9B_MODEL_SCRIPT:-${SLIME_HOME}/scripts/models/qwen3.5-9B.sh}"
export MODEL_ARGS_EXTRA="--transformer-impl transformer_engine --use-distributed-optimizer"
export TP_SIZE=4 PP_SIZE=1 CP_SIZE=1 EP_SIZE=1 ETP_SIZE=1
# Equal actor/critic TP=4, DP=2 keeps Slime's native worker-to-worker
# value handoff. No Critic-to-Actor redistribution extension is required.
export ACTOR_NUM_NODES=1 ACTOR_NUM_GPUS_PER_NODE=8
export CRITIC_NUM_NODES=1 CRITIC_NUM_GPUS_PER_NODE=8
export ROLLOUT_NUM_GPUS="${CODING_AGENT_ROLLOUT_NUM_GPUS}" ROLLOUT_NUM_GPUS_PER_ENGINE=1
export NUM_ROLLOUT="${CODING_PPO_9B_NUM_ROLLOUT:-60}"
# The four-rollout smoke run has eight optimizer steps. Keep critic warmup at
# four optimizer steps so Megatron's warmup < decay invariant holds.
export PPO_CRITIC_LR_WARMUP_ITERS="${CODING_PPO_9B_CRITIC_LR_WARMUP_ITERS:-4}"
export MAX_TOKENS_PER_GPU="${CODING_PPO_9B_MAX_TOKENS_PER_GPU:-8192}"
export LOG_PROBS_CHUNK_SIZE="${CODING_PPO_9B_LOG_PROBS_CHUNK_SIZE:-2048}"
export FUSED_VOCAB_LOGPROB=0
export SAFACTORY_RL_PATCHES="force_log_probs_recompute,pynvml_compat,exclusive_gpu_topology"
# Slime expresses checkpoint cadence in rollout rounds. Each rollout in this
# recipe contains one optimizer step, so the default is one checkpoint every
# 60 optimizer steps.
export SAVE_INTERVAL="${CODING_PPO_9B_SAVE_INTERVAL:-60}"
export PPO_EXPECTED_SAVE_INTERVAL="${PPO_EXPECTED_SAVE_INTERVAL:-${SAVE_INTERVAL}}"
export WANDB_PROJECT="${CODING_PPO_WANDB_PROJECT:-ppo-campaign-1123}"
export WANDB_GROUP="${CODING_PPO_9B_WANDB_GROUP:-${RUN_ID}}"

export PPO_SCHEDULE_STAGE="coding-agent-9b-$((16 + ROLLOUT_NUM_GPUS))gpu"
export PPO_SCHEDULE_ACTOR_GPUS=8
export PPO_SCHEDULE_CRITIC_GPUS=8
export PPO_SCHEDULE_TRAIN_GPUS=16
export PPO_PHYSICAL_TRAIN_GPUS=16
export PPO_PHYSICAL_ROLLOUT_GPUS="${ROLLOUT_NUM_GPUS}"
export PPO_GPU_NODE_COUNT="$((2 + ROLLOUT_NUM_GPUS / 8))"
export PPO_GPUS_PER_NODE=8
export PPO_SCHEDULE_ROLLOUT_GPUS="${ROLLOUT_NUM_GPUS}"
export PPO_SCHEDULE_EXTERNAL_GPUS=0
export PPO_SCHEDULE_TOTAL_GPUS="$((16 + ROLLOUT_NUM_GPUS))"
export PPO_DATASET_SPLIT_MANIFEST="${CODING_PPO_SPLIT_MANIFEST}"
export PPO_VALIDATION_CONFIG="${CODING_PPO_VALIDATION_CONFIG}"
export AIEVOBOX_EVAL_AGENT_START_CONFIG="${CODING_PPO_EVAL_AGENT_START_CONFIG:-${PPO_CAMPAIGN_REPO_ROOT}/.codex_eval_20261209_swebench_verified_iter59_c16/runtime/agent-start.yaml}"
export SAFACTORY_EVAL_KIND=swebench_verified
export SAFACTORY_EVAL_DATASET="${CODING_PPO_EVAL_DATASET:-${PPO_CAMPAIGN_REPO_ROOT}/.codex_eval_20261209_swebench_verified_iter59_c16/data/verified.cached468.parquet}"
unset SAFACTORY_EVAL_EXCLUDE_DATASET
# Synchronous SWE-bench Verified evaluation: pause rollout/training between
# optimizer rounds, evaluate a deterministic 222-task subset, then resume.
export SAFACTORY_EVAL_INTERVAL="${CODING_PPO_EVAL_INTERVAL:-}"
export SAFACTORY_EVAL_NUM_TASKS="${CODING_PPO_EVAL_NUM_TASKS:-2}"
export AIEVOBOX_EVAL_POOL_SIZE="${CODING_PPO_EVAL_POOL_SIZE:-16}"
export AIEVOBOX_EVAL_MAX_STEPS="${CODING_PPO_EVAL_MAX_STEPS:-64}"

# shellcheck disable=SC1091
source "${PPO_CAMPAIGN_DIR}/common.sh"
# Retain the original PPO hyperparameters; only tighten policy-version lag.
export RL_OFF_BY_N="${CODING_PPO_9B_OFF_BY_N:-1}"
configure_campaign_ppo

mkdir -p "${SAVE_DIR}" "${PPO_CRITIC_SAVE_DIR}" "${DB_ROOT}" "${WANDB_DIR}" "${LOG_ROOT}"
