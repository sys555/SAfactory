#!/usr/bin/env bash

# Qwen3.8-27B + Codex 0.162.1 through the SAfactory RL manager/Gateway and
# the native SandboxClusterBackend worker pool.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
SECRETS_FILE="${CODING_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-sandbox.env}"

if [[ ! -f "${SECRETS_FILE}" ]]; then
  echo "Missing Sandbox secrets file: ${SECRETS_FILE}" >&2
  return 1 2>/dev/null || exit 1
fi

# Gateway routing is experiment-specific and must not be inherited from the
# shared secrets file or the existing 35B experiment.
CODING_GATEWAY_FROM_JOB="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL:-}"
set -a
# shellcheck disable=SC1090
source "${SECRETS_FILE}"
set +a
export CODING_AGENT_SANDBOX_GATEWAY_BASE_URL="${CODING_GATEWAY_FROM_JOB}"

export OPEN_SANDBOX_PROJECT="${OPEN_SANDBOX_PROJECT:-ailab-evobox}"
if [[ -z "${OPEN_SANDBOX_API_KEY:-}" || "${OPEN_SANDBOX_API_KEY}" != *:* ]]; then
  echo "OPEN_SANDBOX_API_KEY must use <accessKeyId>:<signature> format" >&2
  return 1 2>/dev/null || exit 1
fi
if [[ -z "${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL}" ]]; then
  echo "Set CODING_AGENT_SANDBOX_GATEWAY_BASE_URL to the 27B public Gateway /v1/sessions URL" >&2
  return 1 2>/dev/null || exit 1
fi

# Seed the shared 27B training recipe before switching only the environment
# scheduler from nested RJobs to SAfactory's sandbox manager.
export CODING_AGENT_DB_URL="${CODING_AGENT_SANDBOX_DB_URL:-sqlite:////mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/db/coding_agent_qwen3_8_27b_safactory_v2.db}"
export AIEVOBOX_RESET_SQLITE_DB="${CODING_AGENT_SANDBOX_RESET_SQLITE_DB:-true}"
export CODING_AGENT_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"
export CODING_AGENT_EPOCH="${CODING_AGENT_EPOCH:-1}"
export CODING_AGENT_ACTOR_NUM_NODES="${CODING_AGENT_ACTOR_NUM_NODES:-2}"
export CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE="${CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE:-8}"
export CODING_AGENT_ROLLOUT_NUM_GPUS="${CODING_AGENT_ROLLOUT_NUM_GPUS:-16}"
export CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE="${CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE:-2}"
export CODING_AGENT_TP_SIZE="${CODING_AGENT_TP_SIZE:-4}"
export CODING_AGENT_PP_SIZE="${CODING_AGENT_PP_SIZE:-2}"
export CODING_AGENT_CP_SIZE="${CODING_AGENT_CP_SIZE:-1}"
export QWEN3_8_27B_CKPT_DIR="${QWEN3_8_27B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"
export QWEN3_8_27B_LOAD_DIR="${QWEN3_8_27B_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron}"
export QWEN3_8_27B_REF_LOAD_DIR="${QWEN3_8_27B_REF_LOAD_DIR:-${QWEN3_8_27B_LOAD_DIR}}"
export RL_MODEL="qwen3.8-27b"
export LLM_MAX_LENGTH="${LLM_MAX_LENGTH:-131072}"
export ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-8192}"
# Codex does not return the ragged nucleus replay metadata Slime needs. Use
# full-distribution sampling so rollout and trainer log probabilities agree.
export LLM_TOP_P="${LLM_TOP_P:-1.0}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.rjob.sh"

# SAfactory trajectories currently do not carry rollout token log-probs. Force
# Slime to materialize true old-policy log-probs before advantage computation
# instead of relying on the single-update log-prob reuse optimization.
export SAFACTORY_RL_PATCHES="force_log_probs_recompute"

# Load the frozen reference model and report train/kl_loss for monitoring. Both
# coefficients stay at zero, so KL changes neither advantages nor total loss.
export USE_KL_LOSS=true
export KL_LOSS_COEF=0.0
export KL_COEF=0.0

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_8_27b_safactory_v2"
export AIEVOBOX_MODE="sandbox"
export AIEVOBOX_AGENT_CONFIG="${SCRIPT_DIR}/coding_agent_config.sandbox.yaml"
export AIEVOBOX_GATEWAY_BASE_URL="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL%/}"
export AIEVOBOX_GATEWAY_AUTOSTART="1"
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${CODING_AGENT_SANDBOX_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${CODING_AGENT_SANDBOX_GATEWAY_POLL_INTERVAL_S:-5}"
export AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"
export AIEVOBOX_POOL_MULTIPLIER="${CODING_AGENT_SANDBOX_POOL_MULTIPLIER:-1}"
export AIEVOBOX_MAX_WORKERS="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${CODING_AGENT_SANDBOX_AGENT_START_TIMEOUT_S:-3600}"
export AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S="${CODING_AGENT_SANDBOX_STOP_TIMEOUT_S:-300}"
export AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED="${CODING_AGENT_ROLLOUT_WATCHDOG_ENABLED:-true}"
export AIEVOBOX_ROLLOUT_HEALTH_INTERVAL_S="${CODING_AGENT_ROLLOUT_HEALTH_INTERVAL_S:-30}"
export AIEVOBOX_ROLLOUT_NO_PROGRESS_TIMEOUT_S="${CODING_AGENT_ROLLOUT_NO_PROGRESS_TIMEOUT_S:-1200}"
export AIEVOBOX_ROLLOUT_HARD_TIMEOUT_S="${CODING_AGENT_ROLLOUT_HARD_TIMEOUT_S:-14400}"
export AIEVOBOX_ROLLOUT_MAX_PRODUCER_RESTARTS="${CODING_AGENT_ROLLOUT_MAX_PRODUCER_RESTARTS:-2}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${CODING_AGENT_SANDBOX_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${CODING_AGENT_SANDBOX_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_TRAININFO_WORKERS="${CODING_AGENT_SANDBOX_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_GATEWAY_MAX_STEPS="${CODING_AGENT_GATEWAY_MAX_STEPS:-64}"
export RL_OVERSAMPLE="${CODING_AGENT_OVERSAMPLE:-2}"

export ACTOR_NUM_NODES="${CODING_AGENT_ACTOR_NUM_NODES}"
export ACTOR_NUM_GPUS_PER_NODE="${CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE}"
export ROLLOUT_NUM_GPUS="${CODING_AGENT_ROLLOUT_NUM_GPUS}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE}"
export TP_SIZE="${CODING_AGENT_TP_SIZE}"
export PP_SIZE="${CODING_AGENT_PP_SIZE}"
export CP_SIZE="${CODING_AGENT_CP_SIZE}"
export EP_SIZE=1
export ETP_SIZE=1
export SLIME_COLOCATE=false
export OPTIMIZER_CPU_OFFLOAD=true
export TRAIN_ENTRYPOINT="${SCRIPT_DIR}/slime_train_50step.py"
export NUM_ROLLOUT="${SLIME_AGENT_NUM_ROLLOUT:-100}"
export NUM_STEPS_PER_ROLLOUT=1
export SAVE_INTERVAL=50
export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-manual}"
export WANDB_PROJECT="${WANDB_PROJECT:-coding-agent-rl}"
export WANDB_GROUP="${CODING_AGENT_WANDB_GROUP:-coding_agent_qwen3_8_27b_safactory_v2}"
# The training image's W&B build does not expose wandb.util.generate_id.
export WANDB_RANDOM_SUFFIX=false
export LOG_ROOT="${CODING_AGENT_SANDBOX_LOG_ROOT:-${REPO_ROOT}/logs/coding_agent_qwen3_8_27b_safactory_v2}"

RUNTIME_DIR="${CODING_AGENT_SANDBOX_RUNTIME_DIR:-${AIEVOBOX_RUN_DIR:-${LOG_ROOT}/sandbox-runtime}}"
python3 "${SCRIPT_DIR}/prepare_safactory_v2_runtime.py" \
  --template "${SCRIPT_DIR}/config.safactory_v2.yaml" \
  --agent-start-template "${SCRIPT_DIR}/coding_agent_start.sandbox.yaml" \
  --gateway-base-url "${AIEVOBOX_GATEWAY_BASE_URL}" \
  --output-dir "${RUNTIME_DIR}"
export AIEVOBOX_SANDBOX_CONFIG="${RUNTIME_DIR}/config.safactory_v2.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${RUNTIME_DIR}/coding_agent_start.sandbox.yaml"
