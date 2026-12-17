#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# Reuse the validated 32-GPU PatchEval topology (2 actor nodes + 1 critic
# node + 1 rollout node) and only override the smoke-test schedule here.
source "${SCRIPT_DIR}/env.sandbox.qwen3_5_9b.32gpu.sh"

export AIEVOBOX_EXAMPLE_NAME="patcheval_qwen3_5_9b_ppo_32gpu_test"
export NUM_ROLLOUT=10
export SAVE_INTERVAL=10
export SAFACTORY_EVAL_INTERVAL=1
export SAFACTORY_EVAL_KIND=swebench_verified
export SAFACTORY_EVAL_DATASET="${REPO_ROOT}/.codex_eval_20261209_swebench_verified_iter59_c16/data/verified.cached468.parquet"
unset SAFACTORY_EVAL_EXCLUDE_DATASET
export PPO_VALIDATION_CONFIG="${REPO_ROOT}/.codex_eval_20261209_swebench_verified_iter59_c16/runtime/agent.yaml"
export AIEVOBOX_EVAL_AGENT_START_CONFIG="${REPO_ROOT}/.codex_eval_20261209_swebench_verified_iter59_c16/runtime/agent-start.yaml"
export SAFACTORY_EVAL_NUM_TASKS=222
export AIEVOBOX_EVAL_POOL_SIZE=16
export AIEVOBOX_EVAL_MAX_STEPS=64
export AIEVOBOX_EVAL_DB_ROOT="${AIEVOBOX_ROOT}/rl/eval-db/${PPO_RUN_ID:-patcheval-qwen35-9b-test-10steps}"
export WANDB_MODE="${PATCHEVAL_WANDB_MODE:-online}"
export WANDB_GROUP="${PATCHEVAL_WANDB_GROUP:-patcheval_qwen3_5_9b_test}"

