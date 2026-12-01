#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
: "${NODE_RANK:?NODE_RANK is required; submit as a distributed RJob}"
: "${NODE_COUNT:?NODE_COUNT is required; submit as a distributed RJob}"
: "${MASTER_ADDR:?MASTER_ADDR is required; submit as a distributed RJob}"
: "${PPO_ENV_FILE:?PPO_ENV_FILE is required}"
: "${PPO_LEARNER_NODE_COUNT:?PPO_LEARNER_NODE_COUNT is required}"

[[ "${NODE_COUNT}" -eq "${PPO_LEARNER_NODE_COUNT}" ]] || {
  echo "Expected ${PPO_LEARNER_NODE_COUNT} learner nodes, got ${NODE_COUNT}" >&2
  exit 1
}
[[ -f "${PPO_ENV_FILE}" ]] || {
  echo "Missing PPO environment file: ${PPO_ENV_FILE}" >&2
  exit 1
}

HEAD_IP="$(getent ahostsv4 "${MASTER_ADDR}" 2>/dev/null | awk 'NR == 1 {print $1}' || true)"
HEAD_IP="${HEAD_IP:-${MASTER_ADDR}}"
HOST_IP="$(getent ahostsv4 "$(hostname)" 2>/dev/null | awk '$1 !~ /^(127\.|10\.244\.)/ {print $1; exit}' || true)"
LOCAL_IP="${SOCKET_IP:-${HOST_IP:-$(hostname -I | awk '{print $1}')}}"
STATUS_ROOT="${PPO_STATUS_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model/ppo-campaign-1123/.rjob-status}"
STATUS_FILE="${STATUS_ROOT}/${PPO_RUN_ID:-ppo-campaign}.success"
mkdir -p "${STATUS_ROOT}"

echo "PPO replica: rank=${NODE_RANK}/${NODE_COUNT} local=${LOCAL_IP} head=${HEAD_IP}"

if [[ "${PPO_SANDBOX_MODE:-false}" == true && "${PPO_SANDBOX_PREPARE_CODING_RUNTIME:-true}" == true ]]; then
  export DATA_ROOT="${DATA_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model/ppo-campaign-1123/${PPO_RUN_ID:-sandbox-run}}"
  bash "${ROOT}/rl/examples/coding_agent/prepare_safactory_v2_training.sh"
fi

if [[ "${NODE_RANK}" != 0 ]]; then
  python3 - "${HEAD_IP}" "${PPO_RAY_HEAD_TIMEOUT_S:-900}" <<'PY'
import socket
import sys
import time

host, timeout = sys.argv[1], int(sys.argv[2])
deadline = time.monotonic() + timeout
while True:
    try:
        with socket.create_connection((host, 6379), timeout=2):
            break
    except OSError:
        if time.monotonic() >= deadline:
            raise SystemExit(f"Ray head {host}:6379 was not ready within {timeout}s")
        time.sleep(2)
PY
  ray stop --force || true
  set +e
  ray start --address="${HEAD_IP}:6379" --node-ip-address="${LOCAL_IP}" \
    --num-gpus=8 --num-cpus="${PPO_RAY_CPUS_PER_NODE:-80}" \
    --disable-usage-stats --block
  ray_status=$?
  set -e
  [[ -f "${STATUS_FILE}" ]] && exit 0
  exit "${ray_status}"
fi

rm -f "${STATUS_FILE}"
ray stop --force || true
ray start --head --node-ip-address="${HEAD_IP}" --port=6379 \
  --dashboard-host=0.0.0.0 --dashboard-port=8265 \
  --num-gpus=8 --num-cpus="${PPO_RAY_CPUS_PER_NODE:-80}" --disable-usage-stats

deadline=$((SECONDS + ${PPO_RAY_CLUSTER_TIMEOUT_S:-1200}))
while true; do
  alive="$({
    ray list nodes --address="http://${HEAD_IP}:8265" \
      --filter='state=ALIVE' --format=json 2>/dev/null || true
  } | python3 -c 'import json, sys; print(len(json.load(sys.stdin)))' 2>/dev/null || echo 0)"
  echo "Ray nodes ready: ${alive}/${NODE_COUNT}"
  if [[ "${alive}" -ge "${NODE_COUNT}" ]]; then
    break
  fi
  (( SECONDS < deadline )) || {
    echo "Only ${alive}/${NODE_COUNT} Ray nodes joined before timeout" >&2
    exit 1
  }
  sleep 3
done

export MASTER_ADDR="${HEAD_IP}"
export RAY_ADDRESS="http://${HEAD_IP}:8265"
export SKIP_RAY_START=true
export BUFFER_SERVER_HOST="${HEAD_IP}"
export LLM_PROXY_HOST="${HEAD_IP}"
export AIEVOBOX_GATEWAY_HOST="${HEAD_IP}"
export CODING_AGENT_GATEWAY_HOST="${HEAD_IP}"

ensure_rank0_service() {
  python3 "${ROOT}/rl/examples/coding_agent/ensure_rank0_adapter_service.py" \
    --name "${CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME:-slime-coding-agent-32gpu-exp1-adapter}" \
    --rjob-name "${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-${PPO_RJOB_NAME:-ppo-coding9}}}" \
    --port "${CODING_AGENT_GATEWAY_PORT:-18001}" \
    --namespace "${CODING_AGENT_SANDBOX_RJOB_NAMESPACE:-${KUBEBRAIN_NAMESPACE:-ailab-safeshared}}" \
    --replica-index "${KUBEBRAIN_REPLICA:-0}"
}

SERVICE_RECONCILER_PID=""
if [[ "${PPO_SANDBOX_MODE:-false}" == true ]]; then
  export SAFACTORY_GATEWAY_INSTANCE_ID="${SAFACTORY_GATEWAY_INSTANCE_ID:-${JOB_ID:-rjob}-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')}"
  ensure_rank0_service
  (
    while sleep "${CODING_AGENT_RANK0_SERVICE_RECONCILE_INTERVAL_S:-30}"; do
      if ! ensure_rank0_service; then
        echo "Rank 0 adapter Service reconcile failed; retrying" >&2
      fi
    done
  ) >"${STATUS_ROOT}/${PPO_RUN_ID:-ppo-campaign}.rank0-service-reconciler.log" 2>&1 &
  SERVICE_RECONCILER_PID=$!
fi

cleanup() {
  if [[ -n "${SERVICE_RECONCILER_PID}" ]]; then
    kill "${SERVICE_RECONCILER_PID}" 2>/dev/null || true
  fi
  ray stop --force || true
}
trap cleanup EXIT INT TERM

bash "${ROOT}/rl/examples/ppo_campaign_1123/run_phase.sh" "${PPO_ENV_FILE}"
touch "${STATUS_FILE}"
