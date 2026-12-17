#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
: "${NODE_RANK:?NODE_RANK is required; submit as a distributed RJob}"
: "${NODE_COUNT:?NODE_COUNT is required; submit as a distributed RJob}"
: "${MASTER_ADDR:?MASTER_ADDR is required; submit as a distributed RJob}"
: "${PPO_ENV_FILE:?PPO_ENV_FILE is required}"
: "${PPO_LEARNER_NODE_COUNT:?PPO_LEARNER_NODE_COUNT is required}"

# Ray prestarts one Python worker per advertised logical CPU when the first
# driver connects. Advertising all 80 pod CPUs caused an 80-worker startup
# storm on the head node: GCS stopped responding and Dashboard JobHead timed
# out after 300s waiting for a Job Agent. Eight-GPU PPO nodes need at most one
# CPU slot per GPU actor plus service headroom, so keep the Ray-visible count
# deliberately below the pod CPU limit.
PPO_RAY_CPUS_PER_NODE="${PPO_RAY_CPUS_PER_NODE:-16}"
if [[ ! "${PPO_RAY_CPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || (( PPO_RAY_CPUS_PER_NODE < 8 )); then
  echo "PPO_RAY_CPUS_PER_NODE must be an integer >= 8: ${PPO_RAY_CPUS_PER_NODE}" >&2
  exit 2
fi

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
PPO_RAY_LAUNCH_ID="${PPO_RAY_LAUNCH_ID:-${PPO_RUN_ID:-ppo-campaign}}"
if [[ ! "${PPO_RAY_LAUNCH_ID}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "PPO_RAY_LAUNCH_ID contains unsafe path characters: ${PPO_RAY_LAUNCH_ID}" >&2
  exit 2
fi
HEAD_READY_FILE="${STATUS_ROOT}/${PPO_RAY_LAUNCH_ID}.ray-head-ready"
mkdir -p "${STATUS_ROOT}"

echo "PPO replica: rank=${NODE_RANK}/${NODE_COUNT} local=${LOCAL_IP} head=${HEAD_IP}"

# Lease workers reuse their pods between runs.  Always clear the previous
# run's local Ray runtime before this rank waits for or starts a new cluster.
# Ray owns the Megatron/SGLang workers, so `ray stop` is the scoped way to
# release their GPU processes without matching unrelated Python processes.
stop_process_pattern() {
  local label="$1"
  local pattern="$2"

  pkill -TERM -f "${pattern}" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! pgrep -f "${pattern}" >/dev/null; then
      return 0
    fi
    sleep 0.25
  done
  pkill -KILL -f "${pattern}" 2>/dev/null || true
  if pgrep -f "${pattern}" >/dev/null; then
    echo "Failed to stop stale ${label}" >&2
    pgrep -af "${pattern}" >&2 || true
    return 1
  fi
}

stop_local_ppo_services() {
  # These patterns intentionally match only services launched by this PPO
  # entrypoint.  In particular, they do not match the public reverse proxy.
  stop_process_pattern \
    "rollout buffer server" \
    '^.*/python([0-9.]*)? .*/SAfactory/rl/buffer_server[.]py( .*)?$'
  stop_process_pattern \
    "local Gateway" \
    '^python3 -m gateway --config .*/gateway[.]rl[.]generated[.]yaml$'
}

cleanup_stale_ppo_runtime() {
  echo "Cleaning stale PPO runtime on rank ${NODE_RANK}"
  ray stop --force || true
  stop_local_ppo_services
}

cleanup_stale_ppo_runtime

if [[ "${PPO_SANDBOX_MODE:-false}" == true && "${PPO_SANDBOX_PREPARE_CODING_RUNTIME:-true}" == true ]]; then
  export DATA_ROOT="${DATA_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model/ppo-campaign-1123/${PPO_RUN_ID:-sandbox-run}}"
  bash "${ROOT}/rl/examples/coding_agent/prepare_safactory_v2_training.sh"
fi

if [[ "${NODE_RANK}" != 0 ]]; then
  # Port 6379 opens before `ray start --head` has registered its own raylet.
  # Joining workers at that point can overload GCS and make the head's startup
  # fail with GetNodeInfo DEADLINE_EXCEEDED. Rank 0 writes this launch-specific
  # marker only after `ray start --head` returns successfully.
  head_ready_deadline=$((SECONDS + ${PPO_RAY_HEAD_TIMEOUT_S:-900}))
  while true; do
    if [[ -f "${HEAD_READY_FILE}" ]] && [[ "$(cat "${HEAD_READY_FILE}")" == "${HEAD_IP}" ]]; then
      break
    fi
    (( SECONDS < head_ready_deadline )) || {
      echo "Ray head readiness marker was not published within ${PPO_RAY_HEAD_TIMEOUT_S:-900}s: ${HEAD_READY_FILE}" >&2
      exit 1
    }
    sleep 2
  done
  # Keep the worker alive and retry the complete Ray join if a transient GCS
  # failure occurs after the fully initialized head published readiness.
  worker_deadline=$((SECONDS + ${PPO_RAY_HEAD_TIMEOUT_S:-900}))
  worker_attempt=0
  while true; do
    ray stop --force || true
    worker_attempt=$((worker_attempt + 1))
    echo "Starting Ray worker attempt ${worker_attempt} (head=${HEAD_IP}:6379)"
    set +e
    ray start --address="${HEAD_IP}:6379" --node-ip-address="${LOCAL_IP}" \
      --num-gpus=8 --num-cpus="${PPO_RAY_CPUS_PER_NODE}" \
      --disable-usage-stats --block
    ray_status=$?
    set -e
    [[ -f "${STATUS_FILE}" ]] && exit 0
    if (( SECONDS >= worker_deadline )); then
      echo "Ray worker failed after ${worker_attempt} attempts" >&2
      exit "${ray_status}"
    fi
    echo "Ray worker join failed (status=${ray_status}); retrying after GCS readiness" >&2
    sleep "${PPO_RAY_WORKER_RETRY_INTERVAL_S:-5}"
  done
fi

rm -f "${STATUS_FILE}" "${HEAD_READY_FILE}"

ray start --head --node-ip-address="${HEAD_IP}" --port=6379 \
  --dashboard-host=0.0.0.0 --dashboard-port=8265 \
  --num-gpus=8 --num-cpus="${PPO_RAY_CPUS_PER_NODE}" --disable-usage-stats
head_ready_tmp="${HEAD_READY_FILE}.tmp.$$"
printf '%s\n' "${HEAD_IP}" > "${head_ready_tmp}"
mv -f "${head_ready_tmp}" "${HEAD_READY_FILE}"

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

# Node ALIVE status alone is insufficient: JobHead can be up while no
# Dashboard Job Agent has registered. Exercise the exact API used by the
# Slime launch before starting the buffer and gateway so a broken control
# plane fails early with a precise error instead of a misleading 504 later.
job_agent_attempt=0
job_agent_max_attempts="${PPO_RAY_JOB_AGENT_MAX_ATTEMPTS:-2}"
while true; do
  job_agent_attempt=$((job_agent_attempt + 1))
  echo "Checking Ray Job Agent (attempt ${job_agent_attempt}/${job_agent_max_attempts})"
  set +e
  ray job submit --address="http://${HEAD_IP}:8265" -- \
    python3 -c 'print("ray-job-agent-ready")'
  job_agent_status=$?
  set -e
  if (( job_agent_status == 0 )); then
    break
  fi
  if (( job_agent_attempt >= job_agent_max_attempts )); then
    echo "Ray Job Agent was not ready after ${job_agent_attempt} attempts" >&2
    exit "${job_agent_status}"
  fi
  sleep "${PPO_RAY_JOB_AGENT_RETRY_INTERVAL_S:-5}"
done

export MASTER_ADDR="${HEAD_IP}"
export RAY_ADDRESS="http://${HEAD_IP}:8265"
export SKIP_RAY_START=true
export BUFFER_SERVER_HOST="${HEAD_IP}"
export LLM_PROXY_HOST="${HEAD_IP}"
export AIEVOBOX_GATEWAY_HOST="${HEAD_IP}"
export CODING_AGENT_GATEWAY_HOST="${HEAD_IP}"
export PPO_ROLLOUT_MANAGER_NODE_IP="${PPO_ROLLOUT_MANAGER_NODE_IP:-${HEAD_IP}}"

ensure_rank0_service() {
  python3 "${ROOT}/rl/examples/coding_agent/ensure_rank0_adapter_service.py" \
    --name "${CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME:-slime-coding-agent-32gpu-exp1-adapter}" \
    --rjob-name "${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-${PPO_RJOB_NAME:-ppo-coding9}}}" \
    --port "${CODING_AGENT_GATEWAY_PORT:-18001}" \
    --namespace "${CODING_AGENT_SANDBOX_RJOB_NAMESPACE:-${KUBEBRAIN_NAMESPACE:-ailab-safeshared}}" \
    --replica-index "${KUBEBRAIN_REPLICA:-0}"
}

wait_for_rank0_service_dns() {
  local service_name="${CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME:-slime-coding-agent-32gpu-exp1-adapter}"
  local namespace="${CODING_AGENT_SANDBOX_RJOB_NAMESPACE:-${KUBEBRAIN_NAMESPACE:-ailab-safeshared}}"
  local service_host="${service_name}.${namespace}.svc"
  local timeout_s="${CODING_AGENT_RANK0_SERVICE_DNS_TIMEOUT_S:-120}"
  local deadline=$((SECONDS + timeout_s))

  while ! getent ahostsv4 "${service_host}" >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      echo "Rank 0 adapter Service did not resolve within ${timeout_s}s: ${service_host}" >&2
      echo "rjob=${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-${PPO_RJOB_NAME:-unknown}}} replica=${KUBEBRAIN_REPLICA:-unknown}" >&2
      return 1
    fi
    sleep 2
  done
  echo "Rank 0 adapter Service DNS ready: ${service_host}"
}

SERVICE_RECONCILER_PID=""
if [[ "${PPO_SANDBOX_MODE:-false}" == true ]]; then
  export SAFACTORY_GATEWAY_INSTANCE_ID="${SAFACTORY_GATEWAY_INSTANCE_ID:-${JOB_ID:-rjob}-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')}"
  ensure_rank0_service
  # The original SWE-Smith 9B route is public Gateway -> rank-0 Service.
  # The training pod itself is not a consumer of the Service DNS name, and
  # some BrainPP execution clusters do not publish that control-plane Service
  # into the pod's DNS view.  Keep the local DNS check available for direct
  # in-cluster routes, but do not make it a prerequisite for the public route.
  if [[ "${CODING_AGENT_RANK0_SERVICE_DNS_CHECK:-false}" == true ]]; then
    wait_for_rank0_service_dns
  fi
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
  rm -f "${HEAD_READY_FILE}"
  if [[ -n "${SERVICE_RECONCILER_PID}" ]]; then
    kill "${SERVICE_RECONCILER_PID}" 2>/dev/null || true
  fi
  cleanup_stale_ppo_runtime || true
}
trap cleanup EXIT INT TERM

if [[ "${SAFACTORY_DUAL_POLICY_PPO:-false}" == true ]]; then
  bash "${ROOT}/rl/examples/ppo_campaign_1123/run_dual_policy_phase.sh"
else
  bash "${ROOT}/rl/examples/ppo_campaign_1123/run_phase.sh" "${PPO_ENV_FILE}"
fi
touch "${STATUS_FILE}"
