#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
SCRIPT_DIR="${ROOT}/rl/examples/patcheval"
RUN_ID="${PPO_RUN_ID:-20261201-patcheval-qwen38-27b-tp8-ppo-32gpu-sandbox}"
JOB_NAME="${PPO_RJOB_NAME:-ppo-patcheval-27b-tp8-32gpu-sandbox-1201}"
PUBLIC_GATEWAY="${PATCHEVAL_SANDBOX_GATEWAY_BASE_URL:-}"
# The dedicated public reverse proxy points to this PatchEval Service.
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
PUBLIC_GATEWAY="${PUBLIC_GATEWAY:-${PATCHEVAL_SANDBOX_GATEWAY_BASE_URL:-}}"
: "${PUBLIC_GATEWAY:?Configure PATCHEVAL_SANDBOX_GATEWAY_BASE_URL in PatchEval secrets}"
export PATCHEVAL_SANDBOX_GATEWAY_BASE_URL="${PUBLIC_GATEWAY}"

preflight_extra_args=()
if [[ "${PATCHEVAL_DEFER_EXTERNAL_CRITIC_CONVERSION:-}" == true ]]; then
  preflight_extra_args+=(--defer-external-critic-conversion)
fi
"${PREFLIGHT_PYTHON}" "${SCRIPT_DIR}/preflight_qwen35_9b_ppo_32gpu_sandbox.py" \
  --profile "${PREFLIGHT_PROFILE}" \
  --env-file "${ENV_FILE}" \
  --gateway-base-url "${PUBLIC_GATEWAY}" \
  --expected-gateway-upstream "${INTERNAL_GATEWAY}" \
  --secrets-file "${SECRETS_FILE}" "${preflight_extra_args[@]}"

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
campaign_preflight_args=()
if [[ "${PATCHEVAL_CONVERT_CRITIC_BEFORE_TRAIN:-false}" == true ]]; then
  campaign_preflight_args+=(--defer-critic-check)
fi
bash "${ROOT}/rl/examples/ppo_campaign_1123/preflight.sh" "${ENV_FILE}" "${campaign_preflight_args[@]}"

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
  "PATCHEVAL_SANDBOX_POOL_SIZE=${PATCHEVAL_SANDBOX_POOL_SIZE:-58}"
  "PATCHEVAL_SANDBOX_MAX_WORKERS=${PATCHEVAL_SANDBOX_MAX_WORKERS:-${PATCHEVAL_SANDBOX_POOL_SIZE:-58}}"
  "PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY=${PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY:-1}"
  "CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME=${SERVICE_NAME}"
  "CODING_AGENT_SANDBOX_RJOB_NAMESPACE=${NAMESPACE}"
  "CODING_AGENT_GATEWAY_PORT=8400"
)

# Keep role-specific initialization settings consistent on submitter and all
# training replicas. Do not forward unrelated training sessions' credentials.
for setting in PPO_MEGATRON_ROLE_TEMPLATE PATCHEVAL_PPO_CRITIC_LOAD_DIR \
  PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR PATCHEVAL_NUM_ROLLOUT PATCHEVAL_27B_SAVE_INTERVAL \
  PATCHEVAL_EXTERNAL_CRITIC_SOURCE PATCHEVAL_EXTERNAL_CRITIC_REFERENCE; do
  if [[ -n "${!setting:-}" ]]; then
    rjob_env+=("${setting}=${!setting}")
  fi
done

if [[ "${PATCHEVAL_CONVERT_CRITIC_BEFORE_TRAIN:-false}" == true ]]; then
  rjob_env+=("PATCHEVAL_CONVERT_CRITIC_BEFORE_TRAIN=true")
  RJOB_ENTRYPOINT="${SCRIPT_DIR}/external_critic_rjob_entrypoint.sh"
else
  RJOB_ENTRYPOINT="${ROOT}/rl/examples/ppo_campaign_1123/rjob_entrypoint.sh"
fi

TRAINING_ENTRYPOINT="${RJOB_ENTRYPOINT}"
USE_GPU_LEASE="${PATCHEVAL_USE_GPU_LEASE:-false}"
if [[ "${USE_GPU_LEASE}" == true ]]; then
  LEASE_ROOT="${PATCHEVAL_GPU_LEASE_ROOT:-${ROOT}/logs/patcheval-gpu-leases}"
  LEASE_BASE_ID="${PATCHEVAL_GPU_LEASE_ID:-${JOB_NAME}}"
  LEASE_TTL_SECONDS="${PATCHEVAL_GPU_LEASE_TTL_SECONDS:-86400}"
  [[ "${LEASE_BASE_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid GPU lease ID' >&2; exit 2; }
  [[ "${LEASE_TTL_SECONDS}" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid GPU lease TTL' >&2; exit 2; }
  # A private directory is required: writing a lease inbox executes commands.
  (umask 077; mkdir -p "${LEASE_ROOT}")
  for ((rank=0; rank<LEARNER_NODE_COUNT; rank++)); do
    [[ ! -e "${LEASE_ROOT}/${LEASE_BASE_ID}-rank-${rank}" ]] || {
      echo "GPU lease already exists; inspect it instead of submitting again: ${LEASE_BASE_ID}" >&2
      exit 1
    }
  done
  rjob_env+=("LEASE_ROOT=${LEASE_ROOT}" "LEASE_BASE_ID=${LEASE_BASE_ID}" "LEASE_TTL_SECONDS=${LEASE_TTL_SECONDS}")
  RJOB_ENTRYPOINT="${ROOT}/rl/dev/lease_rjob_entrypoint.sh"
fi

python3 "${ROOT}/rl/examples/coding_agent/ensure_rank0_adapter_service.py" \
  --name "${SERVICE_NAME}" --rjob-name "${JOB_NAME}" \
  --port 8400 --namespace "${NAMESPACE}"

rjob submit \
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
  -- bash "${RJOB_ENTRYPOINT}"

if [[ "${USE_GPU_LEASE}" == true ]]; then
  for ((rank=0; rank<LEARNER_NODE_COUNT; rank++)); do
    task_id="$(python3 "${ROOT}/rl/dev/lease_runner.py" \
      --root "${LEASE_ROOT}" --lease-id "${LEASE_BASE_ID}-rank-${rank}" \
      submit --cwd "${ROOT}" --timeout-s "${PATCHEVAL_GPU_TRAIN_TIMEOUT_S:-604800}" \
      --env "PPO_RAY_LAUNCH_ID=${RUN_ID}" -- bash "${TRAINING_ENTRYPOINT}")"
    printf 'Training queued: lease=%s-rank-%s task=%s\n' "${LEASE_BASE_ID}" "${rank}" "${task_id}"
  done
  echo "GPU lease TTL=${LEASE_TTL_SECONDS}s; expiry drains the active task, without interrupting training."
fi
