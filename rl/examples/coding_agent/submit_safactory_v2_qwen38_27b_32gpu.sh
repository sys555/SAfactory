#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SECRETS_FILE="${CODING_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"
if [[ ! -f "${SECRETS_FILE}" ]]; then
  echo "Missing Sandbox secrets file: ${SECRETS_FILE}" >&2
  exit 1
fi
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a
: "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required}"

GATEWAY_BASE_URL="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL:-http://s-20261113131000-q38c1.ailab-evobox.pjh-service.org.cn/v1/sessions}"
RJOB_METADATA_NAME="${CODING_AGENT_SANDBOX_RJOB_METADATA_NAME:-slime-ca-q38-27b-codex-manager-1123-r29}"
RJOB_NAMESPACE="${CODING_AGENT_SANDBOX_RJOB_NAMESPACE:-ailab-safeshared}"
RANK0_SERVICE_NAME="${CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME:-slime-ca-q38-27b-codex-sbx-adapter}"
GATEWAY_PORT="${CODING_AGENT_GATEWAY_PORT:-18001}"
TRAIN_IMAGE="${CODING_AGENT_TRAIN_IMAGE:-registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/szsz:slime-v0.4.0-safactory-v2-sm90-20261112}"
ENV_FILE="${SCRIPT_DIR}/env.safactory_v2_qwen38_27b.sh"
SAFACTORY_RJOB_CONFIG="${SAFACTORY_RJOB_CONFIG:-/mnt/shared-storage-user/leishanzhe/repo/SAfactory/config.yaml}"
if [[ -z "${SAFACTORY_DOCKER_AUTHS:-}" ]]; then
  SAFACTORY_DOCKER_AUTHS="$(python3 "${SCRIPT_DIR}/registry_auth.py" --config "${SAFACTORY_RJOB_CONFIG}")"
fi
SAFACTORY_REGISTRY_HOST_IP="${SAFACTORY_REGISTRY_HOST_IP:-10.102.254.2}"
SAFACTORY_RUNTIME_IMAGE_CACHE_DIR="${SAFACTORY_RUNTIME_IMAGE_CACHE_DIR:-/sandbox-data/results/coding-agent-runtime-image-cache-${RJOB_METADATA_NAME}}"
if [[ "${SAFACTORY_RUNTIME_IMAGE_CACHE_DIR}" != /sandbox-data/results/* ]]; then
  echo "SAFACTORY_RUNTIME_IMAGE_CACHE_DIR must be below /sandbox-data/results: ${SAFACTORY_RUNTIME_IMAGE_CACHE_DIR}" >&2
  exit 1
fi
CODING_AGENT_DEFAULT_DB_URL="sqlite:////mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/db/coding_agent_qwen3_8_27b_safactory_v2_${RJOB_METADATA_NAME}.db"

python3 "${SCRIPT_DIR}/ensure_rank0_adapter_service.py" \
  --name "${RANK0_SERVICE_NAME}" --rjob-name "${RJOB_METADATA_NAME}" \
  --port "${GATEWAY_PORT}" --namespace "${RJOB_NAMESPACE}"

rjob_env=(
  "DISTRIBUTED_JOB=true"
  "DATA_ROOT=${DATA_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-27b-manager}"
  "CODING_AGENT_ENV_FILE=${ENV_FILE}"
  "CODING_AGENT_SANDBOX_GATEWAY_BASE_URL=${GATEWAY_BASE_URL}"
  "CODING_AGENT_SANDBOX_SECRETS_FILE=${SECRETS_FILE}"
  "CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME=${RANK0_SERVICE_NAME}"
  "CODING_AGENT_SANDBOX_RJOB_NAMESPACE=${RJOB_NAMESPACE}"
  "CODING_AGENT_GATEWAY_PORT=${GATEWAY_PORT}"
  "CODING_AGENT_SANDBOX_DB_URL=${CODING_AGENT_SANDBOX_DB_URL:-${CODING_AGENT_DEFAULT_DB_URL}}"
  "CODING_AGENT_SANDBOX_RESET_SQLITE_DB=${CODING_AGENT_SANDBOX_RESET_SQLITE_DB:-true}"
  "CODING_AGENT_SANDBOX_LOG_ROOT=${CODING_AGENT_SANDBOX_LOG_ROOT:-/mnt/shared-storage-user/leishanzhe/repo/SAfactory/logs/coding_agent_qwen3_8_27b_safactory_v2}"
  "CODING_AGENT_WANDB_GROUP=${CODING_AGENT_WANDB_GROUP:-coding_agent_qwen3_8_27b_safactory_v2}"
  "CODING_AGENT_SANDBOX_POOL_SIZE=${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"
  "CODING_AGENT_SANDBOX_MAX_WORKERS=${CODING_AGENT_SANDBOX_MAX_WORKERS:-128}"
  "CODING_AGENT_SANDBOX_POOL_MULTIPLIER=${CODING_AGENT_SANDBOX_POOL_MULTIPLIER:-1}"
  "CODING_AGENT_OVERSAMPLE=${CODING_AGENT_OVERSAMPLE:-2}"
  "CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED=${CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED:-true}"
  "CODING_AGENT_ROLLOUT_HEALTH_INTERVAL_S=${CODING_AGENT_ROLLOUT_HEALTH_INTERVAL_S:-30}"
  "CODING_AGENT_ROLLOUT_NO_PROGRESS_TIMEOUT_S=${CODING_AGENT_ROLLOUT_NO_PROGRESS_TIMEOUT_S:-1200}"
  "CODING_AGENT_ROLLOUT_HARD_TIMEOUT_S=${CODING_AGENT_ROLLOUT_HARD_TIMEOUT_S:-14400}"
  "CODING_AGENT_ROLLOUT_MAX_PRODUCER_RESTARTS=${CODING_AGENT_ROLLOUT_MAX_PRODUCER_RESTARTS:-2}"
  "CODING_AGENT_EPOCH=${CODING_AGENT_EPOCH:-1}"
  "SLIME_AGENT_NVML_VERSION=${SLIME_AGENT_NVML_VERSION:-13.595.45}"
  "LLM_TOP_P=1.0"
  "SAFACTORY_RL_PATCHES=force_log_probs_recompute"
  "USE_KL_LOSS=true"
  "KL_LOSS_COEF=0.0"
  "KL_COEF=0.0"
  "SAFACTORY_DOCKER_AUTHS=${SAFACTORY_DOCKER_AUTHS}"
  "SAFACTORY_REGISTRY_HOST_IP=${SAFACTORY_REGISTRY_HOST_IP}"
  "SAFACTORY_RUNTIME_IMAGE_CACHE_DIR=${SAFACTORY_RUNTIME_IMAGE_CACHE_DIR}"
)

rjob_affinity_args=()
if [[ -n "${CODING_AGENT_RJOB_NEGATIVE_TAGS:-}" ]]; then
  read -r -a negative_tags <<<"${CODING_AGENT_RJOB_NEGATIVE_TAGS}"
  rjob_affinity_args+=(--negative-tags "${negative_tags[@]}")
fi

exec rjob submit \
  --name="${RJOB_METADATA_NAME}" \
  --metadata-name="${RJOB_METADATA_NAME}" \
  --namespace="${RJOB_NAMESPACE}" \
  --replicas=4 \
  --gpu=8 \
  --cpu=82 \
  --memory=1228800 \
  --gang-start=true \
  --regulate-name=true \
  --enable-sshd \
  --enable-self-health=true \
  --self-health-count=3 \
  --grace-period-minutes=2 \
  --termination-grace-period-minutes=1 \
  --enable-auto-replace-node=true \
  "${rjob_affinity_args[@]}" \
  -e "${rjob_env[@]}" \
  --charged-group=safeshared_sp_gpu \
  --private-machine=group \
  --mount=gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share \
  --mount=gpfs://gpfs2/evobox-share-gpfs2:/mnt/shared-storage-user/evobox-share-gpfs2 \
  --mount=gpfs://gpfs1/steai-share:/mnt/shared-storage-user/steai-share \
  --mount=gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe \
  --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
  --image="${TRAIN_IMAGE}" \
  --custom-resources brainpp.cn/fuse=1 \
  --preemptible=no \
  -- bash /mnt/shared-storage-user/leishanzhe/repo/SAfactory/rl/examples/coding_agent/rjob_entrypoint.safactory_v2.sh
