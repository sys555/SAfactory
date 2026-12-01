#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

export PPO_RUN_ID="${PPO_RUN_ID:-20261201-patcheval-qwen38-27b-base-tp4-pp2-ppo-64gpu-sandbox-r2}"
export PPO_RJOB_NAME="${PPO_RJOB_NAME:-ppo-patch27b-tp4pp2-64g-sbox-1201-r2}"
export PATCHEVAL_PPO_ENV_FILE="${SCRIPT_DIR}/env.sandbox.qwen3_8_27b.64gpu.sh"
export PATCHEVAL_PPO_PROFILE=27b-base-64gpu
export PPO_LEARNER_NODE_COUNT=8

exec bash "${SCRIPT_DIR}/submit_qwen38_27b_ppo_32gpu_sandbox.sh"
