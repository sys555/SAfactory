#!/usr/bin/env bash
set -euo pipefail

STAGE="${1:?usage: submit_rjob.sh coding9|coding27|cyber9|cyber27}"
ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
SCRIPT_DIR="${ROOT}/rl/examples/ppo_campaign_1123"

if [[ "${STAGE}" == cyber9 ]]; then
  exec bash "${SCRIPT_DIR}/submit_cyber9_combined_rjob.sh"
fi

case "${STAGE}" in
  coding9)
    learner_nodes=4
    env_file="${SCRIPT_DIR}/env.coding_agent_9b_24gpu.sandbox.sh"
    default_run_id=20261124-coding-agent-9b-sandbox-smoke-v1
    if [[ "${PPO_SKIP_DATASET_PREPARE:-false}" != true ]]; then
      python "${ROOT}/env/coding_agent/prepare_swe_smith_dataset.py" create
    fi
    ;;
  coding27)
    learner_nodes=6
    env_file="${SCRIPT_DIR}/env.coding_agent_27b_96gpu.sandbox.sh"
    default_run_id=20261123-coding-agent-27b
    if [[ "${PPO_SKIP_DATASET_PREPARE:-false}" != true ]]; then
      python "${ROOT}/env/coding_agent/prepare_swe_smith_dataset.py" create
    fi
    ;;
  cyber9)
    learner_nodes=3
    env_file="${SCRIPT_DIR}/env.cyber_9b_32gpu.sh"
    default_run_id="20261124-cyber-9b-${CYBER_PPO_LEARNER_ID:-a}"
    : "${RL_OPPONENT_BASE_URL:?Cyber stage requires the frozen opponent /v1 URL}"
    ;;
  cyber27)
    learner_nodes=9
    env_file="${SCRIPT_DIR}/env.cyber_27b_80gpu.sh"
    default_run_id="20261128-cyber-27b-${CYBER_PPO_LEARNER_ID:-a}"
    : "${RL_OPPONENT_BASE_URL:?Cyber stage requires the frozen opponent /v1 URL}"
    ;;
  *)
    echo "Unknown stage: ${STAGE}; expected coding9, coding27, cyber9, or cyber27" >&2
    exit 2
    ;;
esac

# An explicit recipe also has to reach all distributed workers. Defaults above
# remain unchanged when the caller has not selected an alternate harness.
env_file="${PPO_ENV_FILE:-${env_file}}"
[[ -f "${env_file}" ]] || {
  echo "Missing PPO environment file: ${env_file}" >&2
  exit 1
}

if [[ "${STAGE}" == coding9 || "${STAGE}" == coding27 ]]; then
  if [[ "${STAGE}" == coding9 ]]; then
    rollout_gpus="${CODING_PPO_9B_ROLLOUT_NUM_GPUS:-16}"
    # One whole node per model role; the two models use identical TP/DP.
    training_nodes=2
  else
    rollout_gpus="${CODING_PPO_ROLLOUT_NUM_GPUS:-16}"
    # 27B placement uses 4 actor nodes plus 2 critic nodes.  Keep all
    # training-role nodes separate from the rollout nodes.
    training_nodes=6
  fi
  if [[ ! "${rollout_gpus}" =~ ^[1-9][0-9]*$ ]] || (( rollout_gpus % 8 != 0 )); then
    echo "Coding rollout GPUs must be a positive multiple of 8: ${rollout_gpus}" >&2
    exit 2
  fi
  learner_nodes=$((training_nodes + rollout_gpus / 8))
fi

run_id="${PPO_RUN_ID:-${default_run_id}}"
job_name="${PPO_RJOB_NAME:-ppo-${STAGE}-${run_id}}"
namespace="${PPO_RJOB_NAMESPACE:-ailab-safeshared}"
train_image="${PPO_TRAIN_IMAGE:-registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/szsz:slime-v0.4.0-safactory-v2-sm90-20261112}"

if [[ "${STAGE}" == coding9 || "${STAGE}" == coding27 ]]; then
  if [[ "${STAGE}" == coding9 ]]; then
    coding_group_size="${CODING_PPO_9B_GROUP_SIZE:-1}"
    coding_tasks_per_batch="${CODING_PPO_9B_TASKS_PER_BATCH:-32}"
    coding_train_batch_size="${CODING_PPO_9B_TRAIN_BATCH_SIZE:-32}"
    coding_num_steps_per_rollout="${CODING_PPO_9B_NUM_STEPS_PER_ROLLOUT:-1}"
    default_candidate_pool="${CODING_PPO_9B_CANDIDATE_POOL_SIZE:-48}"
    default_sandbox_oversample=0
    default_sandbox_gateway="http://s-20261110170700-8tpq4.ailab-evobox.pjh-service.org.cn/v1/sessions"
    default_sandbox_service="slime-coding-agent-32gpu-exp1-adapter"
  else
    coding_group_size="${CODING_PPO_GROUP_SIZE:-1}"
    coding_tasks_per_batch="${CODING_PPO_TASKS_PER_BATCH:-32}"
    coding_train_batch_size="${CODING_PPO_TRAIN_BATCH_SIZE:-32}"
    coding_num_steps_per_rollout="${CODING_PPO_NUM_STEPS_PER_ROLLOUT:-1}"
    default_candidate_pool="${CODING_PPO_CANDIDATE_POOL_SIZE:-108}"
    default_sandbox_oversample="$((2 * coding_group_size))"
    default_sandbox_gateway="http://s-20261113131000-q38c1.ailab-evobox.pjh-service.org.cn/v1/sessions"
    default_sandbox_service="slime-ca-q38-27b-codex-sbx-adapter"
  fi
  coding_rollout_trajectories="$((coding_group_size * coding_tasks_per_batch))"
  sandbox_pool_size="${CODING_AGENT_SANDBOX_POOL_SIZE:-${default_candidate_pool}}"
  sandbox_max_workers="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${sandbox_pool_size}}"
  sandbox_oversample="${CODING_AGENT_SANDBOX_OVERSAMPLE:-${default_sandbox_oversample}}"
  if [[ ! "${sandbox_pool_size}" =~ ^[1-9][0-9]*$ ]] || (( sandbox_pool_size < coding_tasks_per_batch )); then
    echo "Sandbox candidate pool must be an integer >= rollout batch size (${coding_tasks_per_batch}): ${sandbox_pool_size}" >&2
    exit 2
  fi
  sandbox_secrets="${CODING_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"
  sandbox_gateway="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL:-${default_sandbox_gateway}}"
  sandbox_service="${CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME:-${default_sandbox_service}}"
  sandbox_port="${CODING_AGENT_GATEWAY_PORT:-18001}"
  [[ -f "${sandbox_secrets}" ]] || {
    echo "Missing Sandbox secrets file: ${sandbox_secrets}" >&2
    exit 1
  }
  set -a
  # shellcheck disable=SC1090
  source "${sandbox_secrets}"
  set +a
  : "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required}"
  sandbox_config="${SAFACTORY_RJOB_CONFIG:-${ROOT}/config.yaml}"
  sandbox_auths="${SAFACTORY_DOCKER_AUTHS:-$(python3 "${SCRIPT_DIR}/../coding_agent/registry_auth.py" --config "${sandbox_config}")}"
  sandbox_cache="${SAFACTORY_RUNTIME_IMAGE_CACHE_DIR:-/sandbox-data/results/swe-smith-runtime-image-cache-v1}"
  sandbox_cache_load_only="${SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY:-false}"

  python3 "${SCRIPT_DIR}/../coding_agent/ensure_rank0_adapter_service.py" \
    --name "${sandbox_service}" --rjob-name "${job_name}" \
    --port "${sandbox_port}" --namespace "${namespace}"
fi

rjob_env=(
  "DISTRIBUTED_JOB=true"
  "PPO_ENV_FILE=${env_file}"
  "PPO_LEARNER_NODE_COUNT=${learner_nodes}"
  "PPO_RUN_ID=${run_id}"
)

if [[ "${PPO_USE_LEASE:-false}" == true ]]; then
  : "${PPO_LEASE_ID_PREFIX:?PPO_USE_LEASE=true requires PPO_LEASE_ID_PREFIX}"
  rjob_env+=(
    "LEASE_ROOT=${PPO_LEASE_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/rl-lease}"
    "LEASE_ID_PREFIX=${PPO_LEASE_ID_PREFIX}"
    "LEASE_TTL_SECONDS=${PPO_LEASE_TTL_SECONDS:-172800}"
  )
fi

if [[ "${STAGE}" == coding9 || "${STAGE}" == coding27 ]]; then
  rjob_env+=(
    "PPO_SANDBOX_MODE=true"
    "PPO_RJOB_NAME=${job_name}"
    "CODING_AGENT_SANDBOX_GATEWAY_BASE_URL=${sandbox_gateway}"
    "CODING_AGENT_SANDBOX_SECRETS_FILE=${sandbox_secrets}"
    "CODING_AGENT_SANDBOX_RANK0_SERVICE_NAME=${sandbox_service}"
    "CODING_AGENT_SANDBOX_RJOB_NAMESPACE=${namespace}"
    "CODING_AGENT_GATEWAY_PORT=${sandbox_port}"
    "CODING_AGENT_SANDBOX_POOL_SIZE=${sandbox_pool_size}"
    "CODING_AGENT_SANDBOX_MAX_WORKERS=${sandbox_max_workers}"
    "CODING_AGENT_SANDBOX_OVERSAMPLE=${sandbox_oversample}"
    "SAFACTORY_DOCKER_AUTHS=${sandbox_auths}"
    "SAFACTORY_REGISTRY_HOST_IP=${SAFACTORY_REGISTRY_HOST_IP:-10.102.254.2}"
    "SAFACTORY_RUNTIME_IMAGE_CACHE_DIR=${sandbox_cache}"
    "SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY=${sandbox_cache_load_only}"
  )
  if [[ "${STAGE}" == coding9 ]]; then
    rjob_env+=(
      "CODING_PPO_9B_GROUP_SIZE=${coding_group_size}"
      "CODING_PPO_9B_TASKS_PER_BATCH=${coding_tasks_per_batch}"
      "CODING_PPO_9B_TRAIN_BATCH_SIZE=${coding_train_batch_size}"
      "CODING_PPO_9B_NUM_STEPS_PER_ROLLOUT=${coding_num_steps_per_rollout}"
      "CODING_PPO_9B_CANDIDATE_POOL_SIZE=${sandbox_pool_size}"
    )
  else
    rjob_env+=(
      "CODING_PPO_GROUP_SIZE=${coding_group_size}"
      "CODING_PPO_TASKS_PER_BATCH=${coding_tasks_per_batch}"
      "CODING_PPO_TRAIN_BATCH_SIZE=${coding_train_batch_size}"
      "CODING_PPO_NUM_STEPS_PER_ROLLOUT=${coding_num_steps_per_rollout}"
      "CODING_PPO_CANDIDATE_POOL_SIZE=${sandbox_pool_size}"
    )
  fi
fi

for name in \
  PPO_OUTPUT_ROOT PPO_DB_ROOT PPO_STATUS_ROOT RL_OPPONENT_BASE_URL RL_OPPONENT_API_KEY \
  CYBER_PPO_LEARNER_ID CYBER_ARENA_START_CONFIG \
  CODING_PPO_ACTOR_LOAD_DIR CODING_PPO_CRITIC_LOAD_DIR CODING_PPO_NUM_ROLLOUT CODING_PPO_DATA_EPOCHS \
  CODING_PPO_DB_URL \
  CODING_PPO_ROLLOUT_NUM_GPUS CODING_PPO_OFF_BY_N CODING_PPO_9B_ROLLOUT_NUM_GPUS \
  CODING_PPO_9B_ACTOR_LOAD_DIR CODING_PPO_9B_CRITIC_LOAD_DIR CODING_PPO_9B_NUM_ROLLOUT \
  CODING_PPO_9B_DB_URL \
  CODING_PPO_9B_DATA_EPOCHS CODING_PPO_9B_OFF_BY_N \
  CODING_AGENT_ROLLOUT_POLL_TIMEOUT_S \
  CODING_AGENT_ROLLOUT_FETCH_INTERVAL_S \
  CODING_AGENT_SANDBOX_AGENT_START_TEMPLATE \
  CODING_PPO_9B_SAVE_INTERVAL CODING_PPO_9B_CRITIC_LR_WARMUP_ITERS \
  PPO_DATA_MOUNT PPO_EXPECTED_SAVE_INTERVAL \
  PPO_RAY_CPUS_PER_NODE PPO_RAY_LAUNCH_ID PPO_RAY_JOB_AGENT_MAX_ATTEMPTS PPO_RAY_JOB_AGENT_RETRY_INTERVAL_S \
  PPO_SANDBOX_PREPARE_CODING_RUNTIME CODING_AGENT_SANDBOX_STARTUP_CONCURRENCY \
  CODING_AGENT_RANK0_SERVICE_DNS_CHECK \
  CODING_PPO_SPLIT_MANIFEST CODING_PPO_VALIDATION_CONFIG \
  CODING_PPO_EVAL_INTERVAL CODING_PPO_EVAL_NUM_TASKS CODING_PPO_EVAL_POOL_SIZE CODING_PPO_EVAL_EXCLUDE_DATASET \
  CYBER_PPO_9B_ACTOR_LOAD_DIR CYBER_PPO_9B_CRITIC_LOAD_DIR CYBER_PPO_9B_NUM_ROLLOUT \
  CYBER_PPO_27B_ACTOR_LOAD_DIR CYBER_PPO_27B_CRITIC_LOAD_DIR CYBER_PPO_27B_NUM_ROLLOUT; do
  if [[ -n "${!name:-}" ]]; then
    rjob_env+=("${name}=${!name}")
  fi
done

echo "Submitting ${STAGE}: ${learner_nodes} x 8 GPUs"
if [[ "${STAGE}" == coding9 || "${STAGE}" == coding27 ]]; then
  echo "Exclusive roles: $((training_nodes * 8)) training GPUs + ${rollout_gpus} rollout GPUs"
fi
if [[ "${STAGE}" == cyber* ]]; then
  echo "Cyber total also requires one separately managed 8-GPU frozen-opponent node"
fi

rjob_command=(bash "${SCRIPT_DIR}/rjob_entrypoint.sh")
lease_restart_args=()
if [[ "${PPO_USE_LEASE:-false}" == true ]]; then
  echo "Lease workers: ${PPO_LEASE_ID_PREFIX}-<NODE_RANK>"
  # The API requires a positive backoffLimit even with restartPolicy=Never.
  lease_restart_args=(--restart-policy=never --backoff_limit=1 --auto-restart=false)
  rjob_command=(
    bash -lc
    'export LEASE_ID="${LEASE_ID_PREFIX}-${NODE_RANK}"; exec bash /mnt/shared-storage-user/leishanzhe/repo/SAfactory/rl/dev/lease_rjob_entrypoint.sh'
  )
fi

exec rjob submit \
  --name="${job_name}" \
  --metadata-name="${job_name}" \
  --namespace="${namespace}" \
  --i-know-i-am-wasting-resource="${PPO_SKIP_CLEAN_POLICY:-true}" \
  --replicas="${learner_nodes}" \
  --gpu=8 \
  --cpu=80 \
  --memory=1228800 \
  --gang-start=true \
  --regulate-name=true \
  --enable-sshd \
  --enable-self-health=false \
  --grace-period-minutes=2 \
  --termination-grace-period-minutes=1 \
  --enable-auto-replace-node="${PPO_ENABLE_AUTO_REPLACE_NODE:-false}" \
  "${lease_restart_args[@]}" \
  -e "${rjob_env[@]}" \
  --charged-group="${PPO_CHARGED_GROUP:-safeshared_sp_gpu}" \
  --private-machine=group \
  --mount=gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share \
  --mount=gpfs://gpfs2/evobox-share-gpfs2:/mnt/shared-storage-user/evobox-share-gpfs2 \
  --mount=gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe \
  --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
  --mount=gpfs://gpfs2/trustcyberdata:/mnt/shared-storage-gpfs2/trustcyberdata \
  --image="${train_image}" \
  --custom-resources brainpp.cn/fuse=1 \
  --preemptible=no \
  -- "${rjob_command[@]}"

