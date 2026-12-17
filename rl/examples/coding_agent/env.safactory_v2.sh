#!/usr/bin/env bash

# Qwen3.6-35B coding-agent rollout through SAfactory v2's native Sandbox mode.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
SECRETS_FILE="${CODING_AGENT_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/leishanzhe/.secrets/safactory-sandbox.env}"

if [[ ! -f "${SECRETS_FILE}" ]]; then
  echo "Missing Sandbox secrets file: ${SECRETS_FILE}" >&2
  return 1 2>/dev/null || exit 1
fi

# Gateway routing belongs to this experiment, not to the shared secrets file.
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
  echo "Set CODING_AGENT_SANDBOX_GATEWAY_BASE_URL to the coding-agent public Gateway /v1/sessions URL" >&2
  return 1 2>/dev/null || exit 1
fi

# Seed the older coding-agent recipe with the 35B model and four-node layout,
# then replace only its rollout runtime with SAfactory v2 Sandbox.
export CODING_AGENT_DB_URL="${CODING_AGENT_SANDBOX_DB_URL:-sqlite:////mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/db/coding_agent_qwen3_6_35b_safactory_v2.db}"
export QWEN3_8_27B_CKPT_DIR="${QWEN3_6_35B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/7da1103448ba36029c34ce1a9a741dfe93ee0c50}"
export QWEN3_8_27B_LOAD_DIR="${QWEN3_6_35B_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron_tp2ep4}"
export QWEN3_8_27B_REF_LOAD_DIR="${QWEN3_6_35B_REF_LOAD_DIR:-${QWEN3_8_27B_LOAD_DIR}}"
export QWEN3_8_27B_MODEL_SCRIPT="${SLIME_HOME:-/root/slime}/scripts/models/qwen3.5-35B-A3B.sh"
export CODING_AGENT_ACTOR_NUM_NODES="${CODING_AGENT_ACTOR_NUM_NODES:-2}"
export CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE="${CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE:-8}"
export CODING_AGENT_ROLLOUT_NUM_GPUS="${CODING_AGENT_ROLLOUT_NUM_GPUS:-16}"
export CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE="${CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE:-2}"
export CODING_AGENT_TP_SIZE="${CODING_AGENT_TP_SIZE:-2}"
export CODING_AGENT_PP_SIZE="${CODING_AGENT_PP_SIZE:-1}"
export CODING_AGENT_CP_SIZE="${CODING_AGENT_CP_SIZE:-1}"
export CODING_AGENT_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"
export CODING_AGENT_EPOCH="${CODING_AGENT_EPOCH:-100}"
export CODING_AGENT_GATEWAY_PORT="${CODING_AGENT_GATEWAY_PORT:-18001}"
export RL_MODEL="${RL_MODEL:-qwen3.6-35b-a3b}"
export LLM_MAX_LENGTH="${LLM_MAX_LENGTH:-96000}"
export ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-32768}"
export MODEL_ARGS_EXTRA="${MODEL_ARGS_EXTRA:---use-distributed-optimizer --transformer-impl transformer_engine --no-rope-fusion --no-gradient-accumulation-fusion}"

# Keep this accuracy-sensitive recipe on Slime's native training math.  An
# explicit empty allowlist also prevents patches inherited from the image or
# submitter environment from being imported through sitecustomize.
export SAFACTORY_RL_PATCHES=""
export FUSED_VOCAB_LOGPROB=0

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.rjob.sh"

# The 35B H200 layout cannot fit optimizer CPU offload inside the 512 GiB
# actor-node cgroup. Keep optimizer state on the 141 GiB GPUs for this recipe.
export OPTIMIZER_CPU_OFFLOAD=false

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_6_35b_safactory_v2"
export AIEVOBOX_MODE="sandbox"
export AIEVOBOX_AGENT_CONFIG="${SCRIPT_DIR}/coding_agent_config.sandbox.yaml"
export AIEVOBOX_GATEWAY_BASE_URL="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL%/}"
export AIEVOBOX_GATEWAY_AUTOSTART="1"
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${CODING_AGENT_SANDBOX_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${CODING_AGENT_SANDBOX_GATEWAY_POLL_INTERVAL_S:-5}"
export AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"
export AIEVOBOX_POOL_MULTIPLIER="${CODING_AGENT_SANDBOX_POOL_MULTIPLIER:-1}"
export AIEVOBOX_MAX_WORKERS="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${CODING_AGENT_SANDBOX_AGENT_START_TIMEOUT_S:-8400}"
export AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S="${CODING_AGENT_SANDBOX_STOP_TIMEOUT_S:-300}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${CODING_AGENT_SANDBOX_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${CODING_AGENT_SANDBOX_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_TRAININFO_WORKERS="${CODING_AGENT_SANDBOX_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_GATEWAY_MAX_STEPS="${CODING_AGENT_GATEWAY_MAX_STEPS:-64}"
export RL_OVERSAMPLE="${CODING_AGENT_OVERSAMPLE:-4}"

export ACTOR_NUM_NODES="${CODING_AGENT_ACTOR_NUM_NODES}"
export ACTOR_NUM_GPUS_PER_NODE="${CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE}"
export ROLLOUT_NUM_GPUS="${CODING_AGENT_ROLLOUT_NUM_GPUS}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE}"
export TP_SIZE="${CODING_AGENT_TP_SIZE}"
export PP_SIZE="${CODING_AGENT_PP_SIZE}"
export CP_SIZE="${CODING_AGENT_CP_SIZE}"
export EP_SIZE="${CODING_AGENT_EP_SIZE:-4}"
export ETP_SIZE=1
export SLIME_COLOCATE=false
export TRAIN_ENTRYPOINT="${SCRIPT_DIR}/slime_train_50step.py"
export NUM_ROLLOUT="${SLIME_AGENT_NUM_ROLLOUT:-100}"
export NUM_STEPS_PER_ROLLOUT=1
export SAVE_INTERVAL=50
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
export LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-512}"
export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-manual}"
export WANDB_PROJECT="${WANDB_PROJECT:-coding-agent-rl}"
export WANDB_GROUP="${WANDB_GROUP:-coding_agent_qwen3_6_35b_safactory_v2}"
export LOG_ROOT="${CODING_AGENT_SANDBOX_LOG_ROOT:-${REPO_ROOT}/logs/coding_agent_qwen3_6_35b_safactory_v2}"

RUNTIME_DIR="${CODING_AGENT_SANDBOX_RUNTIME_DIR:-${AIEVOBOX_RUN_DIR:-${LOG_ROOT}/sandbox-runtime}}"
python3 "${SCRIPT_DIR}/prepare_safactory_v2_runtime.py" \
  --template "${SCRIPT_DIR}/config.safactory_v2.yaml" \
  --agent-start-template "${SCRIPT_DIR}/coding_agent_start.sandbox.yaml" \
  --gateway-base-url "${AIEVOBOX_GATEWAY_BASE_URL}" \
  --output-dir "${RUNTIME_DIR}"
export AIEVOBOX_SANDBOX_CONFIG="${RUNTIME_DIR}/config.safactory_v2.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${RUNTIME_DIR}/coding_agent_start.sandbox.yaml"

