#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
ENV_FILE="${PPO_ENV_FILE:-${ROOT}/rl/examples/ppo_campaign_1123/env.cyber_9b_32gpu.sh}"
: "${PPO_RUN_ID:?PPO_RUN_ID is required}"
: "${BUFFER_SERVER_HOST:?BUFFER_SERVER_HOST is required}"

DUAL_LOG_ROOT="${ROOT}/logs/${PPO_RUN_ID}/dual-policy-launcher"
SHARED_DB_URL="${CYBER_PPO_DB_URL:-sqlite:////mnt/shared-storage-user/evobox-share/leishanzhe/cyber-arena-training/db/${PPO_RUN_ID}.db}"
COORD_ROOT="${PPO_COORD_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/ppo-campaign-1123/.coord/${PPO_RUN_ID}}"
mkdir -p "${DUAL_LOG_ROOT}" "$(dirname -- "${SHARED_DB_URL#sqlite:///}")" "${COORD_ROOT}"

learner_pid=""
opponent_pid=""
cleanup() {
  for pid in "${learner_pid}" "${opponent_pid}"; do
    if [[ -n "${pid}" ]]; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${learner_pid}" "${opponent_pid}"; do
    if [[ -n "${pid}" ]]; then
      wait "${pid}" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

echo "Starting dual Actor PPO run=${PPO_RUN_ID} head=${BUFFER_SERVER_HOST}"

env \
  SAFACTORY_DUAL_POLICY_PPO=true \
  SAFACTORY_POLICY_ID=learner \
  PPO_COORD_ROOT="${COORD_ROOT}" \
  CYBER_PPO_DB_URL="${SHARED_DB_URL}" \
  BUFFER_SERVER_HOST="${BUFFER_SERVER_HOST}" \
  BUFFER_SERVER_PORT=21989 \
  LLM_PROXY_HOST="${BUFFER_SERVER_HOST}" \
  LLM_PROXY_PORT=21990 \
  AIEVOBOX_GATEWAY_HOST="${BUFFER_SERVER_HOST}" \
  AIEVOBOX_GATEWAY_PORT="${CODING_AGENT_GATEWAY_PORT:-8400}" \
  RL_OPPONENT_BASE_URL="http://${BUFFER_SERVER_HOST}:22090/v1" \
  bash "${ROOT}/rl/examples/ppo_campaign_1123/run_phase.sh" "${ENV_FILE}" \
  >"${DUAL_LOG_ROOT}/learner.log" 2>&1 &
learner_pid=$!

env \
  SAFACTORY_DUAL_POLICY_PPO=true \
  SAFACTORY_POLICY_ID=opponent \
  PPO_COORD_ROOT="${COORD_ROOT}" \
  CYBER_PPO_DB_URL="${SHARED_DB_URL}" \
  BUFFER_SERVER_HOST="${BUFFER_SERVER_HOST}" \
  BUFFER_SERVER_PORT=22089 \
  LLM_PROXY_HOST="${BUFFER_SERVER_HOST}" \
  LLM_PROXY_PORT=22090 \
  AIEVOBOX_GATEWAY_HOST="${BUFFER_SERVER_HOST}" \
  AIEVOBOX_GATEWAY_PORT=8401 \
  RL_OPPONENT_BASE_URL="http://${BUFFER_SERVER_HOST}:21990/v1" \
  bash "${ROOT}/rl/examples/ppo_campaign_1123/run_phase.sh" "${ENV_FILE}" \
  >"${DUAL_LOG_ROOT}/opponent.log" 2>&1 &
opponent_pid=$!

set +e
finished_pid=""
wait -n -p finished_pid "${learner_pid}" "${opponent_pid}"
first_status=$?
set -e
if (( first_status != 0 )); then
  echo "Dual PPO trainer pid=${finished_pid:-unknown} failed with status ${first_status}" >&2
  exit "${first_status}"
fi

if [[ "${finished_pid}" == "${learner_pid}" ]]; then
  wait "${opponent_pid}"
else
  wait "${learner_pid}"
fi
trap - EXIT INT TERM
echo "Both dual PPO trainers completed successfully"
