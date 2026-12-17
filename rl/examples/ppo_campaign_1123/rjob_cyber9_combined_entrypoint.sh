#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
: "${NODE_RANK:?NODE_RANK is required; submit as a distributed RJob}"
: "${NODE_COUNT:?NODE_COUNT is required; submit as a distributed RJob}"
: "${PPO_RUN_ID:?PPO_RUN_ID is required}"
: "${CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL:?public Sandbox Gateway URL is required}"

SECRETS_FILE="${CYBER_ARENA_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"
[[ -f "${SECRETS_FILE}" ]] || { echo "Missing Sandbox secrets: ${SECRETS_FILE}" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a
: "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required}"
export OPEN_SANDBOX_PROJECT="${OPEN_SANDBOX_PROJECT:-ailab-evobox}"

LEARNER_NODES=3
OPPONENT_RANK=3
[[ "${NODE_COUNT}" -eq 4 ]] || {
  echo "Cyber 9B combined RJob requires 4 nodes, got ${NODE_COUNT}" >&2
  exit 1
}

# Keep Ray's dashboard/reporter and the frozen opponent on the same validated
# NVML binding used by the successful SWE 9B PPO jobs. This must run even when
# the coding-agent-specific runtime preparation below is disabled.
bash "${ROOT}/rl/examples/ppo_campaign_1123/prepare_nvml_runtime.sh"

if [[ "${SAFACTORY_DUAL_POLICY_PPO:-false}" == true ]]; then
  export PPO_LEARNER_NODE_COUNT=4
  export PPO_ENV_FILE="${ROOT}/rl/examples/ppo_campaign_1123/env.cyber_9b_32gpu.sh"
  export PPO_SANDBOX_MODE=true
  export PPO_SANDBOX_PREPARE_CODING_RUNTIME=false
  exec bash "${ROOT}/rl/examples/ppo_campaign_1123/rjob_entrypoint.sh"
fi

COORD_ROOT="${PPO_COORD_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/ppo-campaign-1123/.coord}/${PPO_RUN_ID}"
START_FILE="${COORD_ROOT}/start"
OPPONENT_URL_FILE="${COORD_ROOT}/opponent_url"
FINISH_FILE="${COORD_ROOT}/learner_finished"
OPPONENT_CHECKPOINT="${CYBER_OPPONENT_HF_CHECKPOINT:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"

wait_for_file() {
  local path=$1
  local timeout=$2
  local deadline=$((SECONDS + timeout))
  until [[ -s "${path}" ]]; do
    (( SECONDS < deadline )) || {
      echo "Timed out waiting for ${path}" >&2
      return 1
    }
    sleep 2
  done
}

if [[ "${NODE_RANK}" -eq 0 ]]; then
  mkdir -p "${COORD_ROOT}"
  rm -f "${OPPONENT_URL_FILE}" "${FINISH_FILE}"
  printf 'start\n' >"${START_FILE}"
fi

if [[ "${NODE_RANK}" -eq "${OPPONENT_RANK}" ]]; then
  wait_for_file "${START_FILE}" "${PPO_COORD_TIMEOUT_S:-900}"
  HOST_IP="$(getent ahostsv4 "$(hostname)" 2>/dev/null | awk '$1 !~ /^(127\.|10\.244\.)/ {print $1; exit}' || true)"
  LOCAL_IP="${SOCKET_IP:-${HOST_IP:-$(hostname -I | awk '{print $1}')}}"
  OPPONENT_URL="http://${LOCAL_IP}:30000/v1"

  bash "${ROOT}/rl/examples/ppo_campaign_1123/serve_opponent.sh" \
    "${OPPONENT_CHECKPOINT}" 30000 &
  server_pid=$!
  cleanup() {
    kill "${server_pid}" 2>/dev/null || true
    wait "${server_pid}" 2>/dev/null || true
  }
  trap cleanup EXIT INT TERM

  deadline=$((SECONDS + ${PPO_OPPONENT_READY_TIMEOUT_S:-1800}))
  until curl -fsS --max-time 10 "${OPPONENT_URL}/models" >/dev/null; do
    kill -0 "${server_pid}" 2>/dev/null || {
      echo "Frozen opponent exited before becoming healthy" >&2
      wait "${server_pid}"
    }
    (( SECONDS < deadline )) || {
      echo "Frozen opponent was not healthy before timeout" >&2
      exit 1
    }
    sleep 3
  done
  printf '%s\n' "${OPPONENT_URL}" >"${OPPONENT_URL_FILE}"
  echo "Frozen opponent ready: ${OPPONENT_URL}"

  while [[ ! -s "${FINISH_FILE}" ]]; do
    kill -0 "${server_pid}" 2>/dev/null || {
      echo "Frozen opponent exited while learner was running" >&2
      wait "${server_pid}"
    }
    sleep 5
  done
  exit "$(cat "${FINISH_FILE}")"
fi

export NODE_COUNT="${LEARNER_NODES}"
export PPO_LEARNER_NODE_COUNT="${LEARNER_NODES}"
export PPO_ENV_FILE="${ROOT}/rl/examples/ppo_campaign_1123/env.cyber_9b_32gpu.sh"
export PPO_SANDBOX_MODE=true
export PPO_SANDBOX_PREPARE_CODING_RUNTIME=false

if [[ "${NODE_RANK}" -eq 0 ]]; then
  finish_learner() {
    local code=$?
    printf '%s\n' "${code}" >"${FINISH_FILE}"
  }
  trap finish_learner EXIT
  wait_for_file "${OPPONENT_URL_FILE}" "${PPO_OPPONENT_READY_TIMEOUT_S:-1800}"
  export RL_OPPONENT_BASE_URL
  RL_OPPONENT_BASE_URL="$(cat "${OPPONENT_URL_FILE}")"
  curl -fsS --max-time 10 "${RL_OPPONENT_BASE_URL%/}/models" >/dev/null
  bash "${ROOT}/rl/examples/ppo_campaign_1123/rjob_entrypoint.sh"
  exit 0
fi

exec bash "${ROOT}/rl/examples/ppo_campaign_1123/rjob_entrypoint.sh"
