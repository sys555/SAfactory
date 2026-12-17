#!/usr/bin/env bash
#
# MiMo Coding Agent RL for Qwen3.8-27B.
#
# This is the SAfactory synchronous GRPO recipe. It follows the launch and
# resource layout uses two 8-GPU nodes for training and one 8-GPU node for
# rollout. Coding environments run separately as CPU-only RJobs.
#
# Usage:
#   bash rl/run_buffer_server.sh rl/examples/coding_agent/env.rjob.sh
#   bash rl/run_slime_generator.sh rl/examples/coding_agent/env.rjob.sh
#
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"

CODING_AGENT_ENV_DIR="${REPO_ROOT}/env/coding_agent"
CODING_AGENT_CONFIG="${CODING_AGENT_ENV_DIR}/coding_agent_config.rjob.yaml"
CODING_AGENT_START_CONFIG="${CODING_AGENT_ENV_DIR}/coding_agent_start.rjob.yaml"

for required_file in \
  "${CODING_AGENT_CONFIG}" \
  "${CODING_AGENT_START_CONFIG}" \
  "${CODING_AGENT_ENV_DIR}/rule_evaluator.py"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing Coding Agent file: ${required_file}" >&2
    exit 1
  fi
done

export AIEVOBOX_EXAMPLE_NAME="coding_agent_qwen3_8_27b"
export AIEVOBOX_ROOT="${AIEVOBOX_ROOT:-${REPO_ROOT}}"
export AIEVOBOX_MODE="rjob"
export AIEVOBOX_RJOB_CONFIG="${AIEVOBOX_RJOB_CONFIG:-${REPO_ROOT}/config.yaml}"
export STORAGE_TYPE="${STORAGE_TYPE:-sqlite}"

CODING_AGENT_DB_STORAGE_DIR="${CODING_AGENT_DB_STORAGE_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/db}"
CODING_AGENT_DB_LINK="${SCRIPT_DIR}/coding_agent_qwen3_8_27b.db"
CODING_AGENT_DB_TARGET="${CODING_AGENT_DB_STORAGE_DIR}/coding_agent_qwen3_8_27b.db"
if [[ "${STORAGE_TYPE}" == "sqlite" && -z "${CODING_AGENT_DB_URL:-}" ]]; then
  mkdir -p "${CODING_AGENT_DB_STORAGE_DIR}"
  if [[ -e "${CODING_AGENT_DB_LINK}" && ! -L "${CODING_AGENT_DB_LINK}" ]]; then
    echo "Refusing to replace existing database: ${CODING_AGENT_DB_LINK}" >&2
    exit 1
  fi
  ln -sfn "${CODING_AGENT_DB_TARGET}" "${CODING_AGENT_DB_LINK}"
fi
export AIEVOBOX_DB_URL="${CODING_AGENT_DB_URL:-sqlite:///${CODING_AGENT_DB_LINK}}"

export AIEVOBOX_DOCKER_IMAGE_ARCHIVE_DIR="${CODING_AGENT_IMAGE_ARCHIVE_DIR:-}"
export AIEVOBOX_DOCKER_PULL_POLICY="${AIEVOBOX_DOCKER_PULL_POLICY:-always}"
export AIEVOBOX_AGENT_CONFIG="${CODING_AGENT_CONFIG}"
export AIEVOBOX_AGENT_START_CONFIG="${CODING_AGENT_START_CONFIG}"
export AIEVOBOX_AGENT_ROOT="${REPO_ROOT}/env"
export AIEVOBOX_MAX_STEPS="${CODING_AGENT_MAX_STEPS:-1}"
export AIEVOBOX_ENABLE_EVALUATION="${AIEVOBOX_ENABLE_EVALUATION:-1}"
export AIEVOBOX_POOL_SIZE="${CODING_AGENT_POOL_SIZE:-41}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${CODING_AGENT_START_TIMEOUT_S:-1800}"
export AIEVOBOX_GATEWAY_MAX_STEPS="${CODING_AGENT_GATEWAY_MAX_STEPS:-64}"

# Match the official Coding Agent batch shape: 8 tasks x 8 trajectories.
export RL_GROUP_SIZE="${CODING_AGENT_GROUP_SIZE:-8}"
export RL_ROLLOUT_GROUP_BATCH_SIZE="${CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE:-8}"
export RL_GLOBAL_BATCH_SIZE="${CODING_AGENT_GLOBAL_BATCH_SIZE:-$((RL_ROLLOUT_GROUP_BATCH_SIZE * RL_GROUP_SIZE))}"
export SLIME_ROLLOUT_BATCH_SIZE="${CODING_AGENT_SLIME_ROLLOUT_BATCH_SIZE:-${RL_ROLLOUT_GROUP_BATCH_SIZE}}"
export SLIME_GLOBAL_BATCH_SIZE="${CODING_AGENT_SLIME_GLOBAL_BATCH_SIZE:-${RL_GLOBAL_BATCH_SIZE}}"
export RL_EPOCH="${CODING_AGENT_EPOCH:-500}"
export RL_MODEL="${RL_MODEL:-qwen3.8-27b}"
export RL_API_KEY="${RL_API_KEY:-openai_api_key}"

export BUFFER_SERVER_HOST="${BUFFER_SERVER_HOST:-127.0.0.1}"
export BUFFER_SERVER_PORT="${BUFFER_SERVER_PORT:-20889}"
export LLM_PROXY_HOST="${LLM_PROXY_HOST:-127.0.0.1}"
export LLM_PROXY_PORT="${LLM_PROXY_PORT:-20890}"
# Total context and maximum generated tokens follow the upstream 128K recipe.
export LLM_MAX_LENGTH="${LLM_MAX_LENGTH:-262144}"
export ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-131072}"
export LLM_TEMPERATURE="${LLM_TEMPERATURE:-1.0}"
export LLM_TOP_P="${LLM_TOP_P:-0.95}"
export AIEVOBOX_GATEWAY_HOST="${CODING_AGENT_GATEWAY_HOST:-$(hostname -i | awk '{print $1}')}"
export AIEVOBOX_GATEWAY_PORT="${CODING_AGENT_GATEWAY_PORT:-8200}"
export AIEVOBOX_GATEWAY_BASE_URL="http://${AIEVOBOX_GATEWAY_HOST}:${AIEVOBOX_GATEWAY_PORT}/v1/sessions"

export SLIME_HOME="${SLIME_HOME:-/root/slime}"
export MEGATRON_HOME="${MEGATRON_HOME:-/root/Megatron-LM}"
export HF_CKPT_DIR="${QWEN3_8_27B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"
export LOAD_DIR="${QWEN3_8_27B_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron}"
export REF_LOAD_DIR="${QWEN3_8_27B_REF_LOAD_DIR:-${LOAD_DIR}}"
export SAVE_DIR="${CODING_AGENT_SAVE_DIR:-/mnt/gpfs2-shared-public/leishanzhe/model/Qwen3.8-27B-coding-agent/$(date +%Y%m%d-%H%M%S)}"
export WANDB_DIR="${CODING_AGENT_WANDB_DIR:-${SCRIPT_DIR}/wandb_logs}"
export LOG_ROOT="${CODING_AGENT_LOG_ROOT:-${AIEVOBOX_ROOT}/logs/coding_agent_qwen3_8_27b}"
export MODEL_SCRIPT="${QWEN3_8_27B_MODEL_SCRIPT:-${SLIME_HOME}/scripts/models/qwen3.5-27B.sh}"
export MODEL_ARGS_ROTARY_BASE=10000000
export MODEL_ARGS_EXTRA="${MODEL_ARGS_EXTRA:---use-distributed-optimizer}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_GPUS="${CODING_AGENT_NUM_GPUS:-8}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_NET="${NCCL_NET:-Socket}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-bond0}"

# Three-node recipe: 16 train GPUs + 8 rollout GPUs.
export ACTOR_NUM_NODES="${CODING_AGENT_ACTOR_NUM_NODES:-2}"
export ACTOR_NUM_GPUS_PER_NODE="${CODING_AGENT_ACTOR_NUM_GPUS_PER_NODE:-8}"
export ROLLOUT_NUM_GPUS="${CODING_AGENT_ROLLOUT_NUM_GPUS:-8}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${CODING_AGENT_ROLLOUT_NUM_GPUS_PER_ENGINE:-2}"
export TRAIN_ENTRYPOINT="${TRAIN_ENTRYPOINT:-${SLIME_HOME}/train.py}"
export ROLLOUT_FUNCTION_PATH="${ROLLOUT_FUNCTION_PATH:-rl.slime_generator.generate_rollout}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-${RL_EPOCH}}"
export LOSS_MASK_TYPE="qwen3_5"
export TRAIN_BACKEND="${TRAIN_BACKEND:-megatron}"
export MEGATRON_TO_HF_MODE="${MEGATRON_TO_HF_MODE:-raw}"
export TP_SIZE="${CODING_AGENT_TP_SIZE:-4}"
export PP_SIZE="${CODING_AGENT_PP_SIZE:-2}"
# TE's all-gather CP attention rejects padding_causal on variable-length rollouts.
# CP=1 uses the same 16 training GPUs as two data-parallel groups instead.
export CP_SIZE="${CODING_AGENT_CP_SIZE:-1}"
export EP_SIZE=1
export ETP_SIZE=1
export RECOMPUTE_GRANULARITY="${RECOMPUTE_GRANULARITY:-full}"
export RECOMPUTE_METHOD="${RECOMPUTE_METHOD:-uniform}"
export RECOMPUTE_NUM_LAYERS="${RECOMPUTE_NUM_LAYERS:-1}"
export ATTENTION_BACKEND="${ATTENTION_BACKEND:-flash}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
export LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-512}"
# Avoid materializing and cloning the full [tokens, vocab/TP] logits tensor.
# Coding Agent trajectories are substantially longer than TMax trajectories,
# so the unfused entropy/log-prob path can exhaust a 140 GiB training GPU even
# with entropy_coef=0. This is the same path used by the working TMax 35B recipe.
export FUSED_VOCAB_LOGPROB="${FUSED_VOCAB_LOGPROB:-1}"
export FUSED_VOCAB_CHUNK="${FUSED_VOCAB_CHUNK:-4096}"
export RECOMPUTE_LOSS_FUNCTION="${RECOMPUTE_LOSS_FUNCTION:-true}"
export TRAJ_TRUNCATION_MAX_SEQ_LEN="${TRAJ_TRUNCATION_MAX_SEQ_LEN:-8192}"
export PYTHONPATH="${REPO_ROOT}/rl/patches${PYTHONPATH:+:${PYTHONPATH}}"

export USE_DYNAMIC_BATCH_SIZE="${USE_DYNAMIC_BATCH_SIZE:-true}"
export USE_DYNAMIC_GLOBAL_BATCH_SIZE="${USE_DYNAMIC_GLOBAL_BATCH_SIZE:-false}"
export CALCULATE_PER_TOKEN_LOSS="${CALCULATE_PER_TOKEN_LOSS:-true}"
export NO_CHECK_NAN_IN_LOSS_AND_GRAD="${NO_CHECK_NAN_IN_LOSS_AND_GRAD:-true}"
export ADVANTAGE_ESTIMATOR="${ADVANTAGE_ESTIMATOR:-grpo}"
# Binary code rewards are sparse initially; keep all-zero groups so a rollout
# step cannot stall while the base model is still learning the task format.
export DAPO_filter="${CODING_AGENT_DAPO_FILTER:-false}"
export GRPO_STD_NORMALIZATION="${GRPO_STD_NORMALIZATION:-false}"
export LR="${LR:-1e-6}"
export LR_DECAY_STYLE="${LR_DECAY_STYLE:-constant}"
export OPTIMIZER="${OPTIMIZER:-adam}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
export ADAM_BETA1="${ADAM_BETA1:-0.9}"
export ADAM_BETA2="${ADAM_BETA2:-0.98}"
export ENTROPY_COEF="${ENTROPY_COEF:-0.0}"
export EPS_CLIP="${EPS_CLIP:-0.2}"
export EPS_CLIP_HIGH="${EPS_CLIP_HIGH:-0.2}"
export USE_KL_LOSS="${USE_KL_LOSS:-true}"
export KL_LOSS_COEF="${KL_LOSS_COEF:-0.0}"
export KL_LOSS_TYPE="${KL_LOSS_TYPE:-low_var_kl}"
export KL_COEF="${KL_COEF:-0.0}"

export SLIME_COLOCATE="${SLIME_COLOCATE:-false}"
export OPTIMIZER_CPU_OFFLOAD="${OPTIMIZER_CPU_OFFLOAD:-true}"
export OMP_NUM_THREADS="${CODING_AGENT_OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${CODING_AGENT_MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${CODING_AGENT_OPENBLAS_NUM_THREADS:-8}"
export DISTRIBUTED_TIMEOUT_MINUTES="${CODING_AGENT_DISTRIBUTED_TIMEOUT_MINUTES:-60}"

export USE_WANDB="${USE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-coding-agent-rl}"
export WANDB_GROUP="${WANDB_GROUP:-coding_agent_qwen3_8_27b}"
export WANDB_TEAM="${WANDB_TEAM:-sys555-ai}"
export WANDB_ALWAYS_USE_TRAIN_STEP="${WANDB_ALWAYS_USE_TRAIN_STEP:-false}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-20}"

export SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.8}"
export SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-fa3}"
export SGLANG_MAMBA_SCHEDULER_STRATEGY="${SGLANG_MAMBA_SCHEDULER_STRATEGY:-extra_buffer}"
export SGLANG_LOG_LEVEL="${SGLANG_LOG_LEVEL:-info}"
export SGLANG_LOG_LEVEL_HTTP="${SGLANG_LOG_LEVEL_HTTP:-error}"
export SGLANG_CUDA_GRAPH_BS="${SGLANG_CUDA_GRAPH_BS:-1 2 4 8 16 32}"
export SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
export SGLANG_CHUNKED_PREFILL_SIZE="${SGLANG_CHUNKED_PREFILL_SIZE:-8192}"
export SGLANG_ENABLE_MIXED_CHUNK="${SGLANG_ENABLE_MIXED_CHUNK:-false}"
export SGLANG_ENABLE_PREFIX_CACHING="${SGLANG_ENABLE_PREFIX_CACHING:-true}"
export SGLANG_ROUTER_POLICY="${SGLANG_ROUTER_POLICY:-manual}"

export PYTHON_BIN="${PYTHON_BIN:-python3}"
export RAY_BIN="${RAY_BIN:-ray}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export RAY_ADDRESS="${RAY_ADDRESS:-http://${MASTER_ADDR}:8265}"
export RAY_PORT="${RAY_PORT:-}"
export SKIP_RAY_START="${SKIP_RAY_START:-true}"
export KILL_PYTHON_BEFORE_RUN="${KILL_PYTHON_BEFORE_RUN:-false}"

export CUSTOM_REWARD_POST_PROCESS_PATH="${CUSTOM_REWARD_POST_PROCESS_PATH:-}"
export SGLANG_LOGGING_CONFIG_PATH="${SGLANG_LOGGING_CONFIG_PATH:-}"
export LLM_PROXY_ENABLE_CONSOLE_LOG="${LLM_PROXY_ENABLE_CONSOLE_LOG:-0}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${AIEVOBOX_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${AIEVOBOX_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_STARTUP_JITTER_S="${AIEVOBOX_LLM_STARTUP_JITTER_S:-0}"
export AIEVOBOX_TRAININFO_WORKERS="${AIEVOBOX_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE="${AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE:-256}"
export AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S="${AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S:-0.01}"
export AIEVOBOX_BUFFER_INCOMPLETE_GROUP_TTL_SECONDS="${AIEVOBOX_BUFFER_INCOMPLETE_GROUP_TTL_SECONDS:-7200}"
export ROLLBUF_HOST="${ROLLBUF_HOST:-${BUFFER_SERVER_HOST}}"
export ROLLBUF_PORT="${ROLLBUF_PORT:-${BUFFER_SERVER_PORT}}"
export SLIME_ROLLBUF_RESTART_TRAINING="${SLIME_ROLLBUF_RESTART_TRAINING:-True}"
export SLIME_N_SAMPLES_PER_PROMPT="${SLIME_N_SAMPLES_PER_PROMPT:-${RL_GROUP_SIZE}}"
export RL_OFF_BY_N="${RL_OFF_BY_N:-3}"
export AIEVOBOX_MESSAGE_CUT="${AIEVOBOX_MESSAGE_CUT:-0}"
export AIEVOBOC_MULTIPLIER="${AIEVOBOC_MULTIPLIER:-1.2}"

export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
