#!/usr/bin/env bash
set -euo pipefail

PATCH_EXTERNAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PATCH_EXTERNAL_STAMP="$(date +%Y%m%d-%H%M%S)"
export PPO_RUN_ID="${PPO_RUN_ID:-${PATCH_EXTERNAL_STAMP}-patcheval-27b-external-critic-ppo-32gpu}"
export PPO_RJOB_NAME="${PPO_RJOB_NAME:-ppo-patch27b-extc-32g-${PATCH_EXTERNAL_STAMP}}"
export PATCHEVAL_PPO_ENV_FILE="${PATCH_EXTERNAL_DIR}/env.sandbox.qwen3_8_27b.external_critic.32gpu.sh"
export PATCHEVAL_PPO_PROFILE=27b-external-critic-32gpu
export PPO_LEARNER_NODE_COUNT=4
export PATCHEVAL_DEFER_EXTERNAL_CRITIC_CONVERSION=true
export PATCHEVAL_CONVERT_CRITIC_BEFORE_TRAIN=true
export PATCHEVAL_NUM_ROLLOUT="${PATCHEVAL_NUM_ROLLOUT:-300}"
export PATCHEVAL_27B_SAVE_INTERVAL="${PATCHEVAL_27B_SAVE_INTERVAL:-60}"
export PATCHEVAL_SANDBOX_POOL_SIZE=128
export PATCHEVAL_SANDBOX_MAX_WORKERS=128
export PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY=3

exec bash "${PATCH_EXTERNAL_DIR}/submit_qwen38_27b_ppo_32gpu_sandbox.sh"
