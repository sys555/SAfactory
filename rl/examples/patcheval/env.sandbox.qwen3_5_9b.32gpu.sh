#!/usr/bin/env bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
SECRETS_FILE="${PATCHEVAL_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env}"
PUBLIC_GATEWAY="${PATCHEVAL_SANDBOX_GATEWAY_BASE_URL:-http://s-20261110152952-mqpjz.ailab-evobox.pjh-service.org.cn/v1/sessions}"
RUN_ID="${PPO_RUN_ID:-patcheval-qwen35-9b-ppo-32gpu-sandbox}"
OUTPUT_ROOT="${PPO_OUTPUT_ROOT:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/patcheval-ppo}"
DB_ROOT="${PPO_DB_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/db}"

[[ -f "${SECRETS_FILE}" ]] || { echo "Missing Sandbox secrets: ${SECRETS_FILE}" >&2; return 1 2>/dev/null || exit 1; }
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a
: "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required}"
export OPEN_SANDBOX_PROJECT="${OPEN_SANDBOX_PROJECT:-ailab-evobox}"

export PATCH_EVAL_GENERATED_DIR="${PATCH_EVAL_GENERATED_DIR:-${SCRIPT_DIR}/generated_pi_sandbox_exp1_js77}"
export PATCHEVAL_DB_URL="${PATCHEVAL_DB_URL:-sqlite:///${DB_ROOT}/${RUN_ID}.db}"
export PATCHEVAL_SAVE_DIR="${PATCHEVAL_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/actor}"
export PATCHEVAL_PPO_CRITIC_SAVE_DIR="${PATCHEVAL_PPO_CRITIC_SAVE_DIR:-${OUTPUT_ROOT}/${RUN_ID}/critic}"
export PATCHEVAL_LOG_ROOT="${PATCHEVAL_LOG_ROOT:-${REPO_ROOT}/logs/${RUN_ID}}"

# Source the validated 9B PPO defaults, then select the 32-GPU topology and
# Sandbox episode backend requested for this run.
export PATCHEVAL_CONFIG_MODE=sandbox
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.rjob.qwen3_5_9b.sh"
export AIEVOBOX_EXAMPLE_NAME=patcheval_qwen3_5_9b_ppo_32gpu_sandbox
export AIEVOBOX_MODE=sandbox
unset AIEVOBOX_RJOB_CONFIG
export AIEVOBOX_AGENT_CONFIG="${PATCH_EVAL_GENERATED_DIR}/patcheval_config.sandbox.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${PATCH_EVAL_GENERATED_DIR}/patcheval_start.sandbox.yaml"
export AIEVOBOX_GATEWAY_BASE_URL="${PUBLIC_GATEWAY%/}"
export AIEVOBOX_GATEWAY_AUTOSTART=1
export AIEVOBOX_GATEWAY_PORT="${PATCHEVAL_GATEWAY_PORT:-8400}"
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${PATCHEVAL_PUBLIC_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${PATCHEVAL_PUBLIC_GATEWAY_POLL_INTERVAL_S:-5}"

export AIEVOBOX_POOL_SIZE="${PATCHEVAL_SANDBOX_POOL_SIZE:-108}"
# Keep the requested Sandbox pool exact. The launcher default is 1.2, which
# would silently turn 108 into 130 and increase platform startup pressure.
export AIEVOBOX_POOL_MULTIPLIER="${PATCHEVAL_SANDBOX_POOL_MULTIPLIER:-1}"
export AIEVOBOX_MAX_WORKERS="${PATCHEVAL_SANDBOX_MAX_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${PATCHEVAL_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${PATCHEVAL_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_TRAININFO_WORKERS="${PATCHEVAL_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${PATCHEVAL_SANDBOX_AGENT_START_TIMEOUT_S:-8400}"
export AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S="${PATCHEVAL_SANDBOX_STOP_TIMEOUT_S:-300}"
export AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED=false
export RL_OVERSAMPLE="${PATCHEVAL_OVERSAMPLE:-0}"

# One trajectory per CVE prompt: 32 distinct prompts become one 32-trajectory
# optimizer batch. The candidate pool is independently 108 Sandboxes.
export RL_GROUP_SIZE=1
export RL_ROLLOUT_GROUP_BATCH_SIZE=32
export SLIME_ROLLOUT_BATCH_SIZE=32
export RL_GLOBAL_BATCH_SIZE=32
export SLIME_GLOBAL_BATCH_SIZE=32
export ROLLOUT_NUM_PROCESS=108
export NUM_STEPS_PER_ROLLOUT=1

# 16 actor + 8 critic + 8 rollout = 32 physical GPUs.
export ACTOR_NUM_NODES=2 ACTOR_NUM_GPUS_PER_NODE=8
export CRITIC_NUM_NODES=1 CRITIC_NUM_GPUS_PER_NODE=8
export ROLLOUT_NUM_GPUS=8 ROLLOUT_NUM_GPUS_PER_ENGINE=1
export TP_SIZE=2 PP_SIZE=1 CP_SIZE=1 EP_SIZE=1 ETP_SIZE=1
export PPO_SCHEDULE_STAGE=patcheval-9b-32gpu-sandbox
export PPO_SCHEDULE_ACTOR_GPUS=16
export PPO_SCHEDULE_CRITIC_GPUS=8
export PPO_SCHEDULE_TRAIN_GPUS=24
export PPO_PHYSICAL_TRAIN_GPUS=24
export PPO_PHYSICAL_ROLLOUT_GPUS=8
export PPO_SCHEDULE_ROLLOUT_GPUS=8
export PPO_SCHEDULE_EXTERNAL_GPUS=0
export PPO_SCHEDULE_TOTAL_GPUS=32
export PPO_GPU_NODE_COUNT=4 PPO_GPUS_PER_NODE=8

export PATCHEVAL_PPO_PREFLIGHT=0
export PPO_USE_MEGATRON_ROLE_CONFIG=true
export PPO_CRITIC_LOAD_DIR="${PATCHEVAL_PPO_CRITIC_LOAD_DIR:-${LOAD_DIR}}"
export PPO_CRITIC_SAVE_DIR="${PATCHEVAL_PPO_CRITIC_SAVE_DIR}"
export PPO_CRITIC_LR_WARMUP_ITERS="${PATCHEVAL_PPO_CRITIC_LR_WARMUP_ITERS:-4}"
export NUM_ROLLOUT=10
export CUSTOM_REWARD_POST_PROCESS_PATH=rl.examples.patcheval.ppo_reward.scale_verifier_reward_for_ppo
export DAPO_filter=false
export WANDB_GROUP="${PATCHEVAL_WANDB_GROUP:-${RUN_ID}}"

RUNTIME_DIR="${PATCHEVAL_SANDBOX_RUNTIME_DIR:-${LOG_ROOT}/sandbox-runtime}"
export PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY="${PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY:-8}"
runtime_extra_args=(--startup-concurrency "${PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY}")
python3 "${REPO_ROOT}/rl/examples/coding_agent/prepare_safactory_v2_runtime.py" \
  --template "${REPO_ROOT}/rl/examples/coding_agent/config.safactory_v2.yaml" \
  --gateway-base-url "${AIEVOBOX_GATEWAY_BASE_URL}" --output-dir "${RUNTIME_DIR}" "${runtime_extra_args[@]}"
export AIEVOBOX_SANDBOX_CONFIG="${RUNTIME_DIR}/config.safactory_v2.yaml"

mkdir -p "${SAVE_DIR}" "${PPO_CRITIC_SAVE_DIR}" "${DB_ROOT}" "${WANDB_DIR}" "${LOG_ROOT}"
