#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
SCRIPT_DIR="${ROOT}/rl/examples/patcheval"
RUN_ID="${PPO_RUN_ID:-20261201-patcheval-qwen38-27b-tp8-ppo-32gpu-sandbox}"
JOB_NAME="${PPO_RJOB_NAME:-ppo-patcheval-27b-tp8-32gpu-sandbox-1201}"
PUBLIC_GATEWAY="${PATCHEVAL_SANDBOX_GATEWAY_BASE_URL:-http://s-20261110152952-mqpjz.ailab-evobox.pjh-service.org.cn/v1/sessions}"
# Reuse the existing service name because the public reverse proxy already
# points to it; ensure_rank0_adapter_service updates its selector to this job.
SERVICE_NAME="${PATCHEVAL_GATEWAY_SERVICE_NAME:-safactory-patcheval-qwen35-9b-gateway}"
NAMESPACE="${PPO_RJOB_NAMESPACE:-ailab-safeshared}"
ENV_FILE="${PATCHEVAL_PPO_ENV_FILE:-${SCRIPT_DIR}/env.sandbox.qwen3_8_27b.32gpu.sh}"
PREFLIGHT_PROFILE="${PATCHEVAL_PPO_PROFILE:-27b-tp8}"
LEARNER_NODE_COUNT="${PPO_LEARNER_NODE_COUNT:-4}"
PREFLIGHT_PYTHON="${PATCHEVAL_PREFLIGHT_PYTHON:-/usr/bin/python3}"
SECRETS_FILE="${PATCHEVAL_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env}"
INTERNAL_GATEWAY="http://${SERVICE_NAME}.${NAMESPACE}.svc:8400"

(( ${#JOB_NAME} < 50 )) || {
  echo "RJob name must be shorter than 50 characters (${#JOB_NAME}): ${JOB_NAME}" >&2
  exit 1
}
[[ -f "${SECRETS_FILE}" ]] || { echo "Missing Sandbox secrets: ${SECRETS_FILE}" >&2; exit 1; }
[[ -x "${PREFLIGHT_PYTHON}" ]] || { echo "Missing preflight Python: ${PREFLIGHT_PYTHON}" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a
: "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required}"

"${PREFLIGHT_PYTHON}" "${SCRIPT_DIR}/preflight_qwen35_9b_ppo_32gpu_sandbox.py" \
  --profile "${PREFLIGHT_PROFILE}" \
  --env-file "${ENV_FILE}" \
  --gateway-base-url "${PUBLIC_GATEWAY}" \
  --expected-gateway-upstream "${INTERNAL_GATEWAY}" \
  --secrets-file "${SECRETS_FILE}"

export PPO_RUN_ID="${RUN_ID}"
# shellcheck disable=SC1090
source "${ENV_FILE}"
export AIEVOBOX_RUN_DIR="${LOG_ROOT}/${RUN_ID}"
export MEGATRON_CONFIG_PATH="${AIEVOBOX_RUN_DIR}/megatron_ppo_roles.yaml"
mkdir -p "${AIEVOBOX_RUN_DIR}"
python3 "${ROOT}/rl/examples/ppo_campaign_1123/render_megatron_ppo_config.py" \
  --output "${MEGATRON_CONFIG_PATH}" \
  --actor-load "${LOAD_DIR}" --actor-save "${SAVE_DIR}" --actor-lr "${LR}" \
  --critic-load "${PPO_CRITIC_LOAD_DIR}" --critic-save "${PPO_CRITIC_SAVE_DIR}" \
  --critic-lr "${PPO_CRITIC_LR}" \
  --critic-lr-warmup-iters "${PPO_CRITIC_LR_WARMUP_ITERS}"
bash "${ROOT}/rl/examples/ppo_campaign_1123/preflight.sh" "${ENV_FILE}"

python3 "${ROOT}/rl/examples/coding_agent/ensure_rank0_adapter_service.py" \
  --name "${SERVICE_NAME}" --rjob-name "${JOB_NAME}" \
  --port 8400 --namespace "${NAMESPACE}"

rjob_env=(
  "DISTRIBUTED_JOB=true"
  "PPO_ENV_FILE=${ENV_FILE}"
  "PPO_LEARNER_NODE_COUNT=${LEARNER_NODE_COUNT}"
  "PPO_RUN_ID=${RUN_ID}"
  "PPO_RJOB_NAME=${JOB_NAME}"
  "PPO_SANDBOX_MODE=true"
  "PPO_SANDBOX_PREPARE_CODING_RUNTIME=false"
  "PATCHEVAL_SANDBOX_GATEWAY_BASE_URL=${PUBLIC_GATEWAY}"
  "PATCHEVAL_SANDBOX_SECRETS_FILE=${SECRETS_FILE}"
  "PATCHEVAL_SANDBOX_POOL_SIZE=108"
  "PATCHEVAL_SANDBOX_MAX_WORKERS=108"
  "CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME=${SERVICE_NAME}"
  "CODING_AGENT_SANDBOX_RJOB_NAMESPACE=${NAMESPACE}"
  "CODING_AGENT_GATEWAY_PORT=8400"
)

exec rjob submit \
  --name="${JOB_NAME}" --metadata-name="${JOB_NAME}" --namespace="${NAMESPACE}" \
  --i-know-i-am-wasting-resource=true --replicas="${LEARNER_NODE_COUNT}" \
  --gpu=8 --cpu=80 --memory=1228800 --gang-start=true --regulate-name=true \
  --enable-sshd --enable-self-health=false --enable-auto-replace-node=false \
  -e "${rjob_env[@]}" --charged-group=safeshared_sp_gpu --private-machine=group \
  --mount=gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share \
  --mount=gpfs://gpfs2/evobox-share-gpfs2:/mnt/shared-storage-user/evobox-share-gpfs2 \
  --mount=gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe \
  --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
  --mount=gpfs://gpfs2/adpc-share:/mnt/shared-storage-gpfs2/adpc-share \
  --mount=gpfs://gpfs2/trustcyberdata:/mnt/shared-storage-gpfs2/trustcyberdata \
  --image=registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/szsz:slime-v0.4.0-safactory-v2-sm90-20261112 \
  --custom-resources brainpp.cn/fuse=1 --preemptible=no \
  -- bash "${ROOT}/rl/examples/ppo_campaign_1123/rjob_entrypoint.sh"
