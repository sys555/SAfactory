#!/usr/bin/env bash

PPO_SANDBOX_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PPO_SANDBOX_REPO_ROOT="$(cd -- "${PPO_SANDBOX_DIR}/../../.." &>/dev/null && pwd)"
PPO_SANDBOX_CODING_DIR="${PPO_SANDBOX_DIR}/../coding_agent"
CODING_AGENT_SANDBOX_SECRETS_FILE="${CODING_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"

if [[ ! -f "${CODING_AGENT_SANDBOX_SECRETS_FILE}" ]]; then
  echo "Missing Sandbox secrets file: ${CODING_AGENT_SANDBOX_SECRETS_FILE}" >&2
  return 1 2>/dev/null || exit 1
fi

# The public route is job-specific. Do not let a value in the shared secrets
# file redirect this run to another experiment's adapter Service.
PPO_SANDBOX_GATEWAY_FROM_JOB="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL:-http://s-20261110170700-8tpq4.ailab-evobox.pjh-service.org.cn/v1/sessions}"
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

# Default to four exclusive nodes: actor 8 + critic 8 + rollout 16 GPUs.
# Replace only the episode runtime that env.rjob.sh selected.
# shellcheck disable=SC1091
source "${PPO_SANDBOX_DIR}/env.coding_agent_9b_24gpu.sh"

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_5_9b_ppo_sandbox_smoke"
export AIEVOBOX_MODE="sandbox"
export AIEVOBOX_AGENT_CONFIG="${PPO_SANDBOX_DIR}/coding_agent_9b_config.sandbox.yaml"
export AIEVOBOX_GATEWAY_BASE_URL="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL%/}"
export AIEVOBOX_GATEWAY_AUTOSTART=1
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${CODING_AGENT_SANDBOX_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${CODING_AGENT_SANDBOX_GATEWAY_POLL_INTERVAL_S:-5}"
# Gateway import plus propagation of the public Service binding can take more
# than two minutes on a cold node.  Keep the buffer server's startup wait and
# Slime's control request aligned instead of cancelling the producer while its
# public route is still converging.
export AIEVOBOX_START_ROLLOUT_TIMEOUT_S="${CODING_AGENT_SANDBOX_START_ROLLOUT_TIMEOUT_S:-900}"
export AIEVOBOX_ROLLOUT_CONTROL_TIMEOUT_S="${CODING_AGENT_SANDBOX_ROLLOUT_CONTROL_TIMEOUT_S:-960}"

# Apply KL as a reward penalty only; do not add a separate KL term to the PPO loss.
export REF_LOAD_DIR="${CODING_PPO_9B_REF_LOAD_DIR:-${LOAD_DIR}}"
export KL_COEF="${CODING_PPO_9B_KL_COEF:-0.001}"
export KL_LOSS_COEF="0.0"
export AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-${CODING_PPO_9B_CANDIDATE_POOL_SIZE:-48}}"
export AIEVOBOX_POOL_MULTIPLIER="${CODING_AGENT_SANDBOX_POOL_MULTIPLIER:-1}"
export AIEVOBOX_MAX_WORKERS="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
# Keep spare copies in each rollout group so transient sandbox/image-pull
# failures do not leave a group permanently below the PPO group size.
# For group_size=1, duplicate copies of the same prompt waste candidate slots.
# Replacement comes from the 16 spare distinct candidates instead.
export RL_OVERSAMPLE="${CODING_AGENT_SANDBOX_OVERSAMPLE:-0}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${CODING_AGENT_SANDBOX_AGENT_START_TIMEOUT_S:-8400}"
export AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S="${CODING_AGENT_SANDBOX_STOP_TIMEOUT_S:-300}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${CODING_AGENT_SANDBOX_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${CODING_AGENT_SANDBOX_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_TRAININFO_WORKERS="${CODING_AGENT_SANDBOX_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED="${CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED:-false}"
# Keep the rollout producer alive across optimizer steps during SWE-Smith PPO.
# Do not stop and recreate the Sandbox launcher after each sealed batch.
# This recipe is for standalone training: avoid eval-triggered producer stops
# and keep rollout on its dedicated GPUs rather than colocating with training.
export SAFACTORY_EVAL_INTERVAL=""
export SLIME_COLOCATE=false
export AIEVOBOX_ROLLOUT_POLL_TIMEOUT_S="${CODING_AGENT_ROLLOUT_POLL_TIMEOUT_S:-8}"
export AIEVOBOX_ROLLOUT_FETCH_INTERVAL_S="${CODING_AGENT_ROLLOUT_FETCH_INTERVAL_S:-1}"

PPO_SANDBOX_RUNTIME_DIR="${CODING_AGENT_SANDBOX_RUNTIME_DIR:-${AIEVOBOX_RUN_DIR:-${LOG_ROOT}/sandbox-runtime}}"
python3 "${PPO_SANDBOX_CODING_DIR}/prepare_safactory_v2_runtime.py" \
  --template "${PPO_SANDBOX_CODING_DIR}/config.safactory_v2.yaml" \
  --agent-start-template "${CODING_AGENT_SANDBOX_AGENT_START_TEMPLATE:-${PPO_SANDBOX_DIR}/coding_agent_9b_start.sandbox.yaml}" \
  --gateway-base-url "${AIEVOBOX_GATEWAY_BASE_URL}" \
  --startup-concurrency "${CODING_AGENT_SANDBOX_STARTUP_CONCURRENCY:-8}" \
  --output-dir "${PPO_SANDBOX_RUNTIME_DIR}"
export AIEVOBOX_SANDBOX_CONFIG="${PPO_SANDBOX_RUNTIME_DIR}/config.safactory_v2.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${PPO_SANDBOX_RUNTIME_DIR}/coding_agent_start.sandbox.yaml"

