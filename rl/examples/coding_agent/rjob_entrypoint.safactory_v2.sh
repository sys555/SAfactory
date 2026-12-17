#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
ENV_FILE="${CODING_AGENT_ENV_FILE:-${ROOT}/rl/examples/coding_agent/env.safactory_v2.sh}"
RAY_HEAD_WAIT_TIMEOUT_S="${RAY_HEAD_WAIT_TIMEOUT_S:-900}"
RAY_CLUSTER_WAIT_TIMEOUT_S="${RAY_CLUSTER_WAIT_TIMEOUT_S:-900}"
# Eight CPU-offloaded Megatron ranks fill most of the 512 GiB actor node while
# restoring the optimizer. Let the cgroup enforce the hard limit instead of
# Ray preemptively killing one rank based on aggregate usage/page cache.
export RAY_memory_usage_threshold="${CODING_AGENT_RAY_MEMORY_USAGE_THRESHOLD:-0.99}"
export RAY_memory_monitor_refresh_ms="${CODING_AGENT_RAY_MEMORY_MONITOR_REFRESH_MS:-0}"

: "${NODE_RANK:?NODE_RANK is not set; submit with DISTRIBUTED_JOB=true}"
: "${NODE_COUNT:?NODE_COUNT is not set; submit with DISTRIBUTED_JOB=true}"
: "${MASTER_ADDR:?MASTER_ADDR is not set; submit with DISTRIBUTED_JOB=true}"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing coding-agent environment file: ${ENV_FILE}" >&2
  exit 1
fi
if [[ "${NODE_COUNT}" -ne 4 ]]; then
  echo "Expected four RJob replicas, got ${NODE_COUNT}" >&2
  exit 1
fi

HEAD_IP="$(getent ahostsv4 "${MASTER_ADDR}" 2>/dev/null | awk 'NR == 1 {print $1}' || true)"
HEAD_IP="${HEAD_IP:-${MASTER_ADDR}}"
HOST_IP="$(getent ahostsv4 "$(hostname)" 2>/dev/null | awk '$1 !~ /^(127\.|10\.244\.)/ {print $1; exit}' || true)"
LOCAL_IP="${SOCKET_IP:-${HOST_IP:-$(hostname -I | awk '{print $1}')}}"
echo "Replica identity: hostname=$(hostname) node_rank=${NODE_RANK}/${NODE_COUNT} local_ip=${LOCAL_IP} head_ip=${HEAD_IP}"

export DATA_ROOT="${DATA_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-35b}"
bash "${ROOT}/rl/examples/coding_agent/prepare_safactory_v2_training.sh"

ensure_rank0_service() {
  python3 "${ROOT}/rl/examples/coding_agent/ensure_rank0_adapter_service.py" \
    --name "${CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME:-slime-coding-agent-32gpu-exp1-adapter}" \
    --rjob-name "${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-slime-coding-agent-32gpu-exp1-v2}}" \
    --port "${CODING_AGENT_GATEWAY_PORT:-18001}" \
    --namespace "${CODING_AGENT_SANDBOX_RJOB_NAMESPACE:-${KUBEBRAIN_NAMESPACE:-ailab-safeshared}}" \
    --replica-index "${KUBEBRAIN_REPLICA}"
}

if [[ "${NODE_RANK}" == "0" ]]; then
  : "${KUBEBRAIN_REPLICA:?KUBEBRAIN_REPLICA is required for Gateway routing}"
  ensure_rank0_service
fi

if [[ "${NODE_RANK}" != "0" ]]; then
  python3 - "${HEAD_IP}" "${RAY_HEAD_WAIT_TIMEOUT_S}" <<'PY'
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
  exec ray start --address="${HEAD_IP}:6379" --node-ip-address="${LOCAL_IP}" \
    --num-gpus=8 --num-cpus=82 --disable-usage-stats --block
fi

ray stop --force || true
ray start --head --node-ip-address="${HEAD_IP}" --port=6379 \
  --dashboard-host=0.0.0.0 --dashboard-port=8265 --num-gpus=8 --num-cpus=82 \
  --disable-usage-stats

python3 - "${HEAD_IP}" "${NODE_COUNT}" "${RAY_CLUSTER_WAIT_TIMEOUT_S}" <<'PY'
import sys
import time
import ray

head, expected, timeout = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.monotonic() + timeout
ray.init(address=f"{head}:6379", logging_level="ERROR")
try:
    while True:
        alive = sum(node.get("Alive", False) for node in ray.nodes())
        print(f"Ray nodes ready: {alive}/{expected}", flush=True)
        if alive >= expected:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f"only {alive}/{expected} Ray nodes joined within {timeout}s")
        time.sleep(3)
finally:
    ray.shutdown()
PY

RUN_ID="$(date +%Y%m%d-%H%M%S)"
RUN_LOG_ROOT="${CODING_AGENT_SANDBOX_LOG_ROOT:-${ROOT}/logs/coding_agent_qwen3_6_35b_safactory_v2}"
export MASTER_ADDR="${HEAD_IP}"
export RAY_ADDRESS="http://${HEAD_IP}:8265"
export BUFFER_SERVER_HOST="${HEAD_IP}"
export LLM_PROXY_HOST="${HEAD_IP}"
export CODING_AGENT_GATEWAY_HOST="${HEAD_IP}"
export AIEVOBOX_RUN_DIR="${RUN_LOG_ROOT}/${RUN_ID}"
export CODING_AGENT_SAVE_DIR="${DATA_ROOT}/runs/${RUN_ID}-safactory-v2/checkpoints"
mkdir -p "${AIEVOBOX_RUN_DIR}" "${CODING_AGENT_SAVE_DIR}"
printf '%s\n' "${AIEVOBOX_RUN_DIR}" > "${RUN_LOG_ROOT}/.current_run"

export SAFACTORY_GATEWAY_INSTANCE_ID="${SAFACTORY_GATEWAY_INSTANCE_ID:-${JOB_ID:-rjob}-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')}"
echo "Coding-agent v2 Sandbox Gateway: public=${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL} target=http://${HEAD_IP}:${CODING_AGENT_GATEWAY_PORT:-18001}"

SERVICE_RECONCILER_PID=""
if [[ "${NODE_RANK}" == "0" ]]; then
  (
    while sleep "${CODING_AGENT_RANK0_SERVICE_RECONCILE_INTERVAL_S:-30}"; do
      if ! ensure_rank0_service; then
        echo "Rank 0 adapter Service reconcile failed; retrying" >&2
      fi
    done
  ) >"${AIEVOBOX_RUN_DIR}/rank0-service-reconciler.log" 2>&1 &
  SERVICE_RECONCILER_PID=$!
fi

bash "${ROOT}/rl/run_buffer_server.sh" "${ENV_FILE}" \
  >"${AIEVOBOX_RUN_DIR}/buffer-launcher.log" 2>&1 &
BUFFER_PID=$!
cleanup() {
  kill "${BUFFER_PID}" 2>/dev/null || true
  if [[ -n "${SERVICE_RECONCILER_PID}" ]]; then
    kill "${SERVICE_RECONCILER_PID}" 2>/dev/null || true
  fi
  ray stop --force || true
}
trap cleanup EXIT INT TERM

until curl -fsS "http://${HEAD_IP}:20889/health" >/dev/null; do
  kill -0 "${BUFFER_PID}"
  sleep 3
done

bash "${ROOT}/rl/run_slime_generator.sh" "${ENV_FILE}"

