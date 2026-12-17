#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${SLIME_AGENT_ROLLOUT_PATH:-direct-sdk}" != direct-sdk ]]; then
  echo "ERROR: this entrypoint only supports direct-SDK rollouts" >&2
  exit 1
fi
# These variables belong to the SAfactory Gateway/DB rollout pipeline. The
# native generator below talks to OpenSandbox through its SDK and computes the
# verifier reward in-process.
unset AIEVOBOX_GATEWAY_BASE_URL AIEVOBOX_GATEWAY_AUTOSTART
unset CODING_AGENT_SANDBOX_GATEWAY_BASE_URL GATEWAY_PROXY_UPSTREAM
export SLIME_AGENT_SANDBOX_BACKEND="${SLIME_AGENT_SANDBOX_BACKEND:-docker}"
if [[ "$SLIME_AGENT_SANDBOX_BACKEND" == safactory ]]; then
  SANDBOX_SECRETS_FILE="${SLIME_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"
  if [[ ! -f "$SANDBOX_SECRETS_FILE" ]]; then
    echo "ERROR: missing Sandbox secrets file: $SANDBOX_SECRETS_FILE" >&2
    exit 1
  fi
  # Endpoint routing is per training run. Preserve the values supplied by the
  # submit command when loading the shared OpenSandbox credentials.
  JOB_ADAPTER_PUBLIC_HOST="${ADAPTER_PUBLIC_HOST:-}"
  JOB_ADAPTER_PUBLIC_PORT="${ADAPTER_PUBLIC_PORT:-80}"
  set -a
  # shellcheck disable=SC1090
  source "$SANDBOX_SECRETS_FILE"
  set +a
  unset AIEVOBOX_GATEWAY_BASE_URL AIEVOBOX_GATEWAY_AUTOSTART
  unset CODING_AGENT_SANDBOX_GATEWAY_BASE_URL GATEWAY_PROXY_UPSTREAM
  ADAPTER_PUBLIC_HOST="$JOB_ADAPTER_PUBLIC_HOST"
  ADAPTER_PUBLIC_PORT="$JOB_ADAPTER_PUBLIC_PORT"
  if [[ -z "${SAFACTORY_DOCKER_AUTHS:-}" ]]; then
    export SAFACTORY_DOCKER_AUTHS="$(python3 "$SCRIPT_DIR/registry_auth.py" \
      --config "${SAFACTORY_RJOB_CONFIG:-/mnt/shared-storage-user/leishanzhe/repo/SAfactory/config.yaml}")"
  fi
fi
export SLIME_AGENT_DOCKER_HOST="${SLIME_AGENT_DOCKER_HOST:-tcp://100.99.17.62:2376}"
export SLIME_AGENT_DOCKER_CONCURRENCY="${SLIME_AGENT_DOCKER_CONCURRENCY:-2}"
export SLIME_AGENT_DOCKER_CPUS="${SLIME_AGENT_DOCKER_CPUS:-3}"
export SLIME_AGENT_DOCKER_MEMORY="${SLIME_AGENT_DOCKER_MEMORY:-7g}"
export SLIME_AGENT_DOCKER_PULL_POLICY="${SLIME_AGENT_DOCKER_PULL_POLICY:-if-not-present}"
export SLIME_AGENT_DOCKER_NETWORK_MODE="${SLIME_AGENT_DOCKER_NETWORK_MODE:-bridge}"
export SLIME_AGENT_DOCKER_NO_PROXY_HOST=""
if [[ "$SLIME_AGENT_SANDBOX_BACKEND" == docker ]]; then
  export SLIME_AGENT_DOCKER_NO_PROXY_HOST="$(python3 -c 'import os; from urllib.parse import urlparse; print(urlparse(os.environ["SLIME_AGENT_DOCKER_HOST"]).hostname or "")')"
fi
export no_proxy="${no_proxy:-127.0.0.1},${SLIME_AGENT_DOCKER_NO_PROXY_HOST}"
export NO_PROXY="$no_proxy"

: "${NODE_RANK:?NODE_RANK is not set; submit with DISTRIBUTED_JOB=true}"
: "${NODE_COUNT:?NODE_COUNT is not set; submit with DISTRIBUTED_JOB=true}"
: "${MASTER_ADDR:?MASTER_ADDR is not set; submit with DISTRIBUTED_JOB=true}"
EXPECTED_NODE_COUNT="${SLIME_AGENT_RJOB_REPLICAS:-4}"
if [[ "$NODE_COUNT" -ne "$EXPECTED_NODE_COUNT" ]]; then
  echo "ERROR: 当前 RJob 有 ${NODE_COUNT} 个副本，预期 ${EXPECTED_NODE_COUNT} 个" >&2
  exit 1
fi

HEAD_IP="$(getent ahostsv4 "$MASTER_ADDR" 2>/dev/null | awk 'NR == 1 {print $1}' || true)"
HEAD_IP="${HEAD_IP:-$MASTER_ADDR}"
# Resolve the physical node hostname to the routable RJob replica address.
# `hostname -I` can put a pod-only 10.244 address first on some H200 nodes.
HOST_IP="$(getent ahostsv4 "$(hostname)" 2>/dev/null | awk '$1 !~ /^(127\.|10\.244\.)/ {print $1; exit}' || true)"
FALLBACK_IP="$(hostname -I | tr ' ' '\n' | awk '$1 !~ /^(127\.|10\.244\.)/ {print $1; exit}')"
LOCAL_IP="${SOCKET_IP:-${HOST_IP:-$FALLBACK_IP}}"
: "${HEAD_IP:?无法解析主节点地址}"
: "${LOCAL_IP:?无法解析当前节点地址}"
echo "Replica identity: hostname=$(hostname) node_rank=${NODE_RANK}/${NODE_COUNT} local_ip=${LOCAL_IP} head_ip=${HEAD_IP}"

GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
if [[ "$GPU_COUNT" -ne 8 ]]; then
  echo "ERROR: 当前节点只有 ${GPU_COUNT} 张 GPU，预期 8 张" >&2
  exit 1
fi

bash "$SCRIPT_DIR/prepare_slime_docker.sh"

export SLIME_AGENT_RAY_NUM_CPUS="${SLIME_AGENT_RAY_NUM_CPUS:-80}"
export SLIME_AGENT_RAY_HEAD_WAIT_TIMEOUT_S="${SLIME_AGENT_RAY_HEAD_WAIT_TIMEOUT_S:-900}"
export SLIME_AGENT_RAY_CLUSTER_WAIT_TIMEOUT_S="${SLIME_AGENT_RAY_CLUSTER_WAIT_TIMEOUT_S:-900}"
export DATA_ROOT="${DATA_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-27b-codex}"
RJOB_COMPLETION_DIR="$DATA_ROOT/.rjob-status"
RJOB_COMPLETION_KEY="${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-slime-coding-agent-32gpu}}"
RJOB_SUCCESS_MARKER="$RJOB_COMPLETION_DIR/${RJOB_COMPLETION_KEY}.success"

if [[ "$NODE_RANK" != 0 ]]; then
  echo "Worker replica waiting for Ray head ${HEAD_IP}:6379"
  python3 - "$HEAD_IP" "$SLIME_AGENT_RAY_HEAD_WAIT_TIMEOUT_S" <<'PY'
import socket
import sys
import time

host = sys.argv[1]
timeout = int(sys.argv[2])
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
  echo "Ray head is ready; rank ${NODE_RANK} is joining from ${LOCAL_IP}"
  ray stop --force || true
  set +e
  ray start \
    --address="${HEAD_IP}:6379" \
    --node-ip-address="$LOCAL_IP" \
    --num-gpus=8 \
    --num-cpus="$SLIME_AGENT_RAY_NUM_CPUS" \
    --disable-usage-stats \
    --block
  ray_status=$?
  set -e
  if [[ -f "$RJOB_SUCCESS_MARKER" ]]; then
    echo "Rank 0 completed successfully; treating Ray GCS shutdown as a clean worker exit"
    exit 0
  fi
  exit "$ray_status"
fi

mkdir -p "$RJOB_COMPLETION_DIR"
rm -f -- "$RJOB_SUCCESS_MARKER"

if [[ "$SLIME_AGENT_SANDBOX_BACKEND" == safactory ]]; then
  : "${KUBEBRAIN_REPLICA:?KUBEBRAIN_REPLICA is required for adapter routing}"
  python3 "$SCRIPT_DIR/ensure_rank0_adapter_service.py" \
    --name "${SLIME_AGENT_RANK0_SERVICE_NAME:-slime-coding-agent-32gpu-adapter}" \
    --rjob-name "${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-slime-coding-agent-32gpu}}" \
    --port 18001 \
    --namespace "${SLIME_AGENT_RJOB_NAMESPACE:-${KUBEBRAIN_NAMESPACE:-ailab-safeshared}}" \
    --replica-index "$KUBEBRAIN_REPLICA"
fi

for key in HF_CHECKPOINT REF_MODEL_PATH PROMPT_DATA \
           SLIME_AGENT_NODE_TARBALL SLIME_AGENT_CODEX_TARBALL; do
  if [[ -z "${!key:-}" || ! -e "${!key}" ]]; then
    echo "ERROR: ${key} 未配置或路径不存在：${!key:-}" >&2
    exit 1
  fi
done

export SLIME_DIR=/root/slime
export SWE_AGENT="${SWE_AGENT:-codex}"
export SLIME_AGENT_ADAPTER_INSTANCE_ID="${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-slime-coding-agent}}"
if [[ "$SWE_AGENT" != codex ]]; then
  echo "ERROR: Qwen3.8-27B recipe requires SWE_AGENT=codex, got: $SWE_AGENT" >&2
  exit 1
fi
export MASTER_ADDR="$HEAD_IP"
export MASTER_PORT=6379
if [[ "$SLIME_AGENT_SANDBOX_BACKEND" == safactory ]]; then
  : "${ADAPTER_PUBLIC_HOST:?safactory backend requires an H Service FQDN in ADAPTER_PUBLIC_HOST}"
  export ADAPTER_PUBLIC_PORT="${ADAPTER_PUBLIC_PORT:-80}"
else
  export ADAPTER_PUBLIC_HOST="${ADAPTER_PUBLIC_HOST:-$HEAD_IP}"
  export ADAPTER_PUBLIC_PORT="${ADAPTER_PUBLIC_PORT:-18001}"
fi
export RAY_NODE_COUNT="${NODE_COUNT}"
export ACTOR_NUM_NODES="${SLIME_AGENT_ACTOR_NUM_NODES:-4}"
export ACTOR_NUM_GPUS_PER_NODE="${SLIME_AGENT_ACTOR_NUM_GPUS_PER_NODE:-8}"
export ROLLOUT_NUM_GPUS="${SLIME_AGENT_ROLLOUT_NUM_GPUS:-32}"
export TP_SIZE="${SLIME_AGENT_TP_SIZE:-4}"
export PP_SIZE="${SLIME_AGENT_PP_SIZE:-2}"
export CP_SIZE="${SLIME_AGENT_CP_SIZE:-4}"
export MODEL_SCRIPT="${SLIME_AGENT_MODEL_SCRIPT:-$SLIME_DIR/scripts/models/qwen3.5-27B.sh}"
export DECODER_LAST_PIPELINE_NUM_LAYERS="${SLIME_AGENT_DECODER_LAST_PIPELINE_NUM_LAYERS:-30}"
export OPTIMIZER_CPU_OFFLOAD="${SLIME_AGENT_OPTIMIZER_CPU_OFFLOAD:-false}"
export EP_SIZE=1
export ETP_SIZE=1
export ROLLOUT_TP_SIZE="${SLIME_AGENT_ROLLOUT_TP_SIZE:-2}"
export SLIME_AGENT_COLOCATE="${SLIME_AGENT_COLOCATE:-1}"
export ROUTER_POLICY="${SLIME_AGENT_ROUTER_POLICY:-manual}"
export SLIME_AGENT_SGLANG_DP_SIZE="${SLIME_AGENT_SGLANG_DP_SIZE:-1}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-8}"
python3 -B "$SCRIPT_DIR/slime_train_50step.py" --check-data-root "$DATA_ROOT"
export RUN_ROOT="$DATA_ROOT/runs/$(date +%Y%m%d-%H%M%S)-${HOSTNAME}"
export SAVE_DIR="$RUN_ROOT/checkpoints"
export SWE_EVAL_TIMEOUT_SEC=1800
export NUM_ROLLOUT="${SLIME_AGENT_NUM_ROLLOUT:-100}"
export GLOBAL_BATCH_SIZE="${SLIME_AGENT_GLOBAL_BATCH_SIZE:-64}"
export ROLLOUT_BATCH_SIZE="${SLIME_AGENT_ROLLOUT_BATCH_SIZE:-8}"
export N_SAMPLES_PER_PROMPT="${SLIME_AGENT_N_SAMPLES_PER_PROMPT:-8}"
export ROLLOUT_TOP_P="${SLIME_AGENT_ROLLOUT_TOP_P:-1.0}"
export TRAIN_SEED="${SLIME_AGENT_TRAIN_SEED:-1234}"
export ROLLOUT_SEED="${SLIME_AGENT_ROLLOUT_SEED:-42}"
export LOAD_DEBUG_ROLLOUT_DATA="${SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA:-}"
export LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE="${SLIME_AGENT_LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}"
mkdir -p "$SAVE_DIR"

cd "$SLIME_DIR"

export CODING_AGENT_SCRIPT_DIR="$SCRIPT_DIR"
install -m 0755 "$SCRIPT_DIR/slime_qwen38_27b_codex_launcher.sh" "$RUN_ROOT/launch.sh"
echo "Checkpoint directory: $SAVE_DIR (every 50 training steps)"
set +e
bash "$RUN_ROOT/launch.sh"
train_status=$?
set -e
if [[ "$train_status" -eq 0 ]]; then
  touch "$RJOB_SUCCESS_MARKER"
fi
exit "$train_status"
