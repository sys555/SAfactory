#!/usr/bin/env bash

PPO_SANDBOX_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PPO_SANDBOX_REPO_ROOT="$(cd -- "${PPO_SANDBOX_DIR}/../../.." &>/dev/null && pwd)"
PPO_SANDBOX_CODING_DIR="${PPO_SANDBOX_DIR}/../coding_agent"
CODING_AGENT_SANDBOX_SECRETS_FILE="${CODING_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"

if [[ ! -f "${CODING_AGENT_SANDBOX_SECRETS_FILE}" ]]; then
  echo "Missing Sandbox secrets file: ${CODING_AGENT_SANDBOX_SECRETS_FILE}" >&2
  return 1 2>/dev/null || exit 1
fi

# Keep the dedicated 27B route even if the shared secrets file contains a
# gateway used by another experiment.
PPO_SANDBOX_GATEWAY_FROM_JOB="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL:-http://s-20261113131000-q38c1.ailab-evobox.pjh-service.org.cn/v1/sessions}"
set -a
# shellcheck disable=SC1090
source "${CODING_AGENT_SANDBOX_SECRETS_FILE}"
set +a
export CODING_AGENT_SANDBOX_GATEWAY_BASE_URL="${PPO_SANDBOX_GATEWAY_FROM_JOB}"

export OPEN_SANDBOX_PROJECT="${OPEN_SANDBOX_PROJECT:-ailab-evobox}"
if [[ -z "${OPEN_SANDBOX_API_KEY:-}" || "${OPEN_SANDBOX_API_KEY}" != *:* ]]; then
  echo "OPEN_SANDBOX_API_KEY must use <accessKeyId>:<signature> format" >&2
  return 1 2>/dev/null || exit 1
fi

# Keep the tested 96-GPU PPO model topology and replace only the episode
# runtime selected by the base Coding-Agent recipe.
# shellcheck disable=SC1091
source "${PPO_SANDBOX_DIR}/env.coding_agent_27b_96gpu.sh"

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_8_27b_ppo_96gpu_sandbox"
export AIEVOBOX_MODE="sandbox"
export AIEVOBOX_AGENT_CONFIG="${PPO_SANDBOX_DIR}/coding_agent_9b_config.sandbox.yaml"
export AIEVOBOX_GATEWAY_BASE_URL="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL%/}"
export AIEVOBOX_GATEWAY_AUTOSTART=1
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${CODING_AGENT_SANDBOX_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${CODING_AGENT_SANDBOX_GATEWAY_POLL_INTERVAL_S:-5}"
export AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-108}"
export AIEVOBOX_POOL_MULTIPLIER="${CODING_AGENT_SANDBOX_POOL_MULTIPLIER:-1}"
export AIEVOBOX_MAX_WORKERS="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export RL_OVERSAMPLE="${CODING_AGENT_SANDBOX_OVERSAMPLE:-$((2 * CODING_AGENT_GROUP_SIZE))}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${CODING_AGENT_SANDBOX_AGENT_START_TIMEOUT_S:-8400}"
export AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S="${CODING_AGENT_SANDBOX_STOP_TIMEOUT_S:-300}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${CODING_AGENT_SANDBOX_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${CODING_AGENT_SANDBOX_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_TRAININFO_WORKERS="${CODING_AGENT_SANDBOX_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"

PPO_SANDBOX_RUNTIME_DIR="${CODING_AGENT_SANDBOX_RUNTIME_DIR:-${AIEVOBOX_RUN_DIR:-${LOG_ROOT}/sandbox-runtime}}"
python3 "${PPO_SANDBOX_CODING_DIR}/prepare_safactory_v2_runtime.py" \
  --template "${PPO_SANDBOX_CODING_DIR}/config.safactory_v2.yaml" \
  --agent-start-template "${PPO_SANDBOX_DIR}/coding_agent_9b_start.sandbox.yaml" \
  --gateway-base-url "${AIEVOBOX_GATEWAY_BASE_URL}" \
  --output-dir "${PPO_SANDBOX_RUNTIME_DIR}"
export AIEVOBOX_SANDBOX_CONFIG="${PPO_SANDBOX_RUNTIME_DIR}/config.safactory_v2.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${PPO_SANDBOX_RUNTIME_DIR}/coding_agent_start.sandbox.yaml"
