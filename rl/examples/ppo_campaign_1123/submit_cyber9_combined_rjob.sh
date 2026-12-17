#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
SCRIPT_DIR="${ROOT}/rl/examples/ppo_campaign_1123"
RUN_ID="${PPO_RUN_ID:-cyber-9b-ppo-4arena-v1}"
JOB_NAME="${PPO_RJOB_NAME:-safactory-cyber-arena-qwen35-9b-ppo-4arena-v1}"
NAMESPACE="${PPO_RJOB_NAMESPACE:-ailab-safeshared}"
SERVICE_NAME="${CYBER_ARENA_RANK0_SERVICE_NAME:-safactory-cyber-arena-qwen35-9b-gateway}"
# Use internal K8s Service instead of external Gateway to avoid conflicts
PUBLIC_GATEWAY="${CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL:-http://${SERVICE_NAME}.${NAMESPACE}.svc:8400/v1/sessions}"
SECRETS_FILE="${CYBER_ARENA_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"
IMAGE="${PPO_TRAIN_IMAGE:-registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/szsz:slime-v0.4.0-safactory-v2-sm90-20261112}"

[[ -f "${SECRETS_FILE}" ]] || { echo "Missing Sandbox secrets: ${SECRETS_FILE}" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a
: "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required}"

python3 "${SCRIPT_DIR}/preflight_cyber9_ppo.py"
if [[ "${CYBER_ARENA_SKIP_PRECREATE_SERVICE:-false}" != true ]]; then
  python3 "${ROOT}/rl/examples/cyber_arena_qwen_schedule/ensure_rank0_gateway_service.py" \
    --name "${SERVICE_NAME}" --rjob-name "${JOB_NAME}" --namespace "${NAMESPACE}" \
    --replica-index 0 --port 8400
fi

exec rjob submit \
  --name="${JOB_NAME}" \
  --metadata-name="${JOB_NAME}" \
  --namespace="${NAMESPACE}" \
  --replicas=4 \
  --gpu=8 \
  --cpu=80 \
  --memory=1228800 \
  --gang-start=true \
  --regulate-name=true \
  --enable-sshd \
  --enable-self-health=false \
  --grace-period-minutes=2 \
  --termination-grace-period-minutes=1 \
  --enable-auto-replace-node=false \
  --i-know-i-am-wasting-resource \
  -e "DISTRIBUTED_JOB=true" \
    "PPO_RUN_ID=${RUN_ID}" \
    "PPO_RJOB_NAME=${JOB_NAME}" \
    "PPO_SANDBOX_MODE=true" \
    "PPO_SANDBOX_PREPARE_CODING_RUNTIME=false" \
    "SAFACTORY_DUAL_POLICY_PPO=true" \
    "CYBER_PPO_LEARNER_ID=${CYBER_PPO_LEARNER_ID:-a}" \
    "CYBER_PPO_SANDBOX_CONCURRENCY=24" \
    "CYBER_PPO_OFF_BY_N=3" \
    "CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL=http://s-20261202145226-nhkpv.ailab-evobox.pjh-service.org.cn/v1/sessions" \
    "CYBER_ARENA_SANDBOX_SECRETS_FILE=${SECRETS_FILE}" \
    "CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME=${SERVICE_NAME}" \
    "CODING_AGENT_SANDBOX_RJOB_NAMESPACE=${NAMESPACE}" \
    "CODING_AGENT_GATEWAY_PORT=8400" \
    "ROLLOUT_TASK_TYPE=cyber_arena" \
  --charged-group="${PPO_CHARGED_GROUP:-safeshared_sp_gpu}" \
  --private-machine=group \
  --mount=gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share \
  --mount=gpfs://gpfs2/evobox-share-gpfs2:/mnt/shared-storage-user/evobox-share-gpfs2 \
  --mount=gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe \
  --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
  --mount=gpfs://gpfs2/trustcyberdata:/mnt/shared-storage-gpfs2/trustcyberdata \
  --mount=gpfs://gpfs2/adpc-share:/mnt/shared-storage-gpfs2/adpc-share \
  --image="${IMAGE}" \
  --custom-resources brainpp.cn/fuse=1 \
  --preemptible=no \
  -- bash "${SCRIPT_DIR}/rjob_cyber9_combined_entrypoint.sh"
