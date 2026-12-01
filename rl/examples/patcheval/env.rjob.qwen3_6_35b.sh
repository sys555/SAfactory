#!/usr/bin/env bash
#
# =============================================================================
# [RJOB MODE] PatchEval RL environment — Qwen3.6-35B-A3B variant
# =============================================================================
# MoE model: 35B total / 3B activated, 40 layers (all MoE), 256 experts,
# GQA num_query_groups=2 (TP must divide 2 -> TP in {1,2}).
# Architecture spec = qwen3.5-35B-A3B.sh (qwen3_5 spec, same family).
#
# Hardware: 3 machines x 8 GPUs = 24 GPUs, non-colocate:
#   - 2 training machines (16 GPUs): TP=2 / PP=1 / CP=1 / EP=4 -> DP=2
#   - 1 rollout machine   (8 GPUs):  4 SGLang engines x 2 GPUs each (35B needs TP=2)
# No colocate -> no release/resume memory cycle -> no mamba state corruption.
#
# Prerequisites:
#   1. AIEVOBOX_RJOB_CONFIG -> ${REPO_ROOT}/config.yaml with valid rjob creds.
#   2. PATCH_EVAL_GENERATED_DIR -> a generated PatchEval rjob config dir
#      (env/patcheval/generate_full_config.py --baseline pi --mode rjob).
#   3. RL gateway on this training pod reachable from RJob pods (100.x pod IPs).
#   4. Qwen3.6-35B-A3B Megatron checkpoint at LOAD_DIR below.
#   5. Ray cluster: 3 nodes x 8 GPU joined (verify before launch).
# =============================================================================
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"

: "${PATCH_EVAL_GENERATED_DIR:?Set PATCH_EVAL_GENERATED_DIR to a generated PatchEval config directory}"
python3 "${SCRIPT_DIR}/check_pi_config.py" "${PATCH_EVAL_GENERATED_DIR}" || { return 1 2>/dev/null || exit 1; }

export AIEVOBOX_EXAMPLE_NAME="patcheval_qwen3_6_35b"
export AIEVOBOX_ROOT="${AIEVOBOX_ROOT:-${REPO_ROOT}}"
export AIEVOBOX_MODE="rjob"
export AIEVOBOX_RJOB_CONFIG="${AIEVOBOX_RJOB_CONFIG:-${REPO_ROOT}/config.yaml}"
export PATCH_EVAL_BASELINE="pi"
export SGLANG_TOOL_CALL_PARSER="${SGLANG_TOOL_CALL_PARSER:-qwen3_coder}"
export PATCH_EVAL_AGENT_EXPERIMENT="exp1"
export STORAGE_TYPE="${STORAGE_TYPE:-sqlite}"
export AIEVOBOX_DB_URL="${PATCHEVAL_DB_URL:-sqlite:///${AIEVOBOX_ROOT}/rl/examples/patcheval/patcheval_qwen3_6_35b.db}"
export DOCKER_HOST="${DOCKER_HOST:-tcp://100.99.17.62:2376}"
export AIEVOBOX_DOCKER_IMAGE_ARCHIVE_DIR="${PATCH_EVAL_IMAGE_ARCHIVE_DIR:-/mnt/shared-storage-user/evobox-share/leishanzhe/dataset/patcheval-images}"
export AIEVOBOX_DOCKER_PULL_POLICY="${AIEVOBOX_DOCKER_PULL_POLICY:-never}"
export AIEVOBOX_AGENT_CONFIG="${PATCH_EVAL_GENERATED_DIR}/patcheval_config.rjob.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${PATCH_EVAL_GENERATED_DIR}/patcheval_start.rjob.yaml"
export AIEVOBOX_AGENT_ROOT="${PATCH_EVAL_GENERATED_DIR}"
export AIEVOBOX_MAX_STEPS="${PATCHEVAL_MAX_STEPS:-60}"
export AIEVOBOX_ENABLE_EVALUATION="${AIEVOBOX_ENABLE_EVALUATION:-1}"
# 4 rollout engines; POOL_SIZE=8 -> 2 concurrent episodes/engine.
export AIEVOBOX_POOL_SIZE="${PATCHEVAL_POOL_SIZE:-8}"
export AIEVOBOX_AGENT_START_TIMEOUT_S="${PATCHEVAL_AGENT_START_TIMEOUT_S:-1200}"
# Hard cap on LLM steps per episode (RL gateway). 60 aligns with the eval
# launcher's --max-steps so train/eval agent exploration budget is identical.
export AIEVOBOX_GATEWAY_MAX_STEPS="${PATCHEVAL_GATEWAY_MAX_STEPS:-60}"

# --- GRPO batch ---
# group_size=2, rollout_batch=4 -> global_batch=8 (must be divisible by DP=2).
# TP=2/PP=1/CP=1 -> DP=2, EP=4 -> 2 data replicas -> 4 samples/replica (grad accum).
export RL_GROUP_SIZE="${PATCHEVAL_GROUP_SIZE:-2}"
export RL_GLOBAL_BATCH_SIZE="${PATCHEVAL_GLOBAL_BATCH_SIZE:-8}"
export RL_ROLLOUT_GROUP_BATCH_SIZE="${PATCHEVAL_ROLLOUT_GROUP_BATCH_SIZE:-4}"
export SLIME_ROLLOUT_BATCH_SIZE="${PATCHEVAL_SLIME_ROLLOUT_BATCH_SIZE:-${RL_ROLLOUT_GROUP_BATCH_SIZE}}"
export SLIME_GLOBAL_BATCH_SIZE="${PATCHEVAL_SLIME_GLOBAL_BATCH_SIZE:-${RL_GLOBAL_BATCH_SIZE}}"
export RL_EPOCH="${PATCHEVAL_EPOCH:-100}"
export RL_MODEL="${RL_MODEL:-model}"
export RL_API_KEY="${RL_API_KEY:-openai_api_key}"

export BUFFER_SERVER_HOST="${BUFFER_SERVER_HOST:-127.0.0.1}"
export BUFFER_SERVER_PORT="${BUFFER_SERVER_PORT:-18889}"
export LLM_PROXY_HOST="${LLM_PROXY_HOST:-127.0.0.1}"
export LLM_PROXY_PORT="${LLM_PROXY_PORT:-18890}"
export LLM_MAX_LENGTH="${LLM_MAX_LENGTH:-65536}"
export ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-32768}"
export LLM_TEMPERATURE="${LLM_TEMPERATURE:-1.0}"
export AIEVOBOX_GATEWAY_HOST="${PATCHEVAL_GATEWAY_HOST:-$(hostname -i | awk '{print $1}')}"
export AIEVOBOX_GATEWAY_PORT="${PATCHEVAL_GATEWAY_PORT:-8000}"
export AIEVOBOX_GATEWAY_BASE_URL="http://${AIEVOBOX_GATEWAY_HOST}:${AIEVOBOX_GATEWAY_PORT}/v1/sessions"

export SLIME_HOME="${SLIME_HOME:-/root/slime}"
export MEGATRON_HOME="${MEGATRON_HOME:-/root/Megatron-LM}"
# Model: Qwen3.6-35B-A3B
# HF_CKPT_DIR  -> HF format (for config.json / architecture), public snapshot.
# LOAD_DIR     -> Megatron format (for weights), user's converted checkpoint.
# REF_LOAD_DIR -> same Megatron checkpoint for reference policy.
export HF_CKPT_DIR="${QWEN3_6_35B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/7da1103448ba36029c34ce1a9a741dfe93ee0c50}"
export LOAD_DIR="${QWEN3_6_35B_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron_tp2ep4}"
export REF_LOAD_DIR="${QWEN3_6_35B_REF_LOAD_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.6-35B-A3B_megatron_tp2ep4}"
export SAVE_DIR="${PATCHEVAL_SAVE_DIR:-${AIEVOBOX_ROOT}/rl/examples/patcheval/checkpoints/Qwen3.6-35B-A3B_megatron}"
export WANDB_DIR="${PATCHEVAL_WANDB_DIR:-${AIEVOBOX_ROOT}/rl/examples/patcheval/wandb_logs}"
export LOG_ROOT="${PATCHEVAL_LOG_ROOT:-${AIEVOBOX_ROOT}/logs/patcheval_qwen3_6_35b}"
export MODEL_SCRIPT="${QWEN3_6_35B_MODEL_SCRIPT:-${SLIME_HOME}/scripts/models/qwen3.5-35B-A3B.sh}"
export MODEL_ARGS_ROTARY_BASE=10000000
# ZeRO distributed optimizer (shard gradients across DP=2).
# Critical: without this, per-rank grad buffer = 70GB, with ZeRO-2 = 35GB.
# Note: --overlap-cpu-optimizer-d2h-h2d removed — caused optimizer build hang on MoE.
# (flex/deepep from official SFT script need EP>=8; with EP=2 we use default alltoall)
export MODEL_ARGS_EXTRA="${MODEL_ARGS_EXTRA:---use-distributed-optimizer}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_GPUS="${PATCHEVAL_NUM_GPUS:-8}"

# Multi-node NCCL: disable IB, force TCP.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_NET="${NCCL_NET:-Socket}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
# 3 training machines -> 2 training machines (16 GPUs): TP=2 / PP=1 / CP=1 / EP=4 -> DP=2.
# CP=1: disabled — hybrid GDN model (linear+full attention) has NCCL deadlock with CP>1.
# EP=4: 256 experts / 4 = 64 experts/rank, alltoall within single machine (no cross-node NCCL).
export ACTOR_NUM_NODES="${PATCHEVAL_ACTOR_NUM_NODES:-2}"
export ACTOR_NUM_GPUS_PER_NODE="${PATCHEVAL_ACTOR_NUM_GPUS_PER_NODE:-8}"
# Rollout on 1 machine (8 GPUs): 4 engines x 2 GPUs each (35B needs TP=2).
export ROLLOUT_NUM_GPUS="${PATCHEVAL_ROLLOUT_NUM_GPUS:-8}"
export ROLLOUT_NUM_GPUS_PER_ENGINE="${PATCHEVAL_ROLLOUT_NUM_GPUS_PER_ENGINE:-2}"
export TRAIN_ENTRYPOINT="${TRAIN_ENTRYPOINT:-${SLIME_HOME}/train.py}"
export ROLLOUT_FUNCTION_PATH="${ROLLOUT_FUNCTION_PATH:-rl.slime_generator.generate_rollout}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-10}"
export LOSS_MASK_TYPE="qwen3_5"
export TRAIN_BACKEND="${TRAIN_BACKEND:-megatron}"
export MEGATRON_TO_HF_MODE="${MEGATRON_TO_HF_MODE:-raw}"
# TP=2 (GQA num_query_groups=2), PP=1, CP=1, EP=4 -> DP=2.
# CP=1: hybrid GDN model (30 linear_attention + 10 full_attention layers) deadlocks
#   with CP>1 — CP ring attention only works for full_attention layers, linear_attention
#   layers cause NCCL barrier deadlock (silent hang, no error).
# EP=4: 256 experts / 4 = 64 experts/rank, ~4.5B params/rank.
#   4 TP-groups per machine -> EP=4 stays within one machine (no cross-node alltoall).
# With --use-distributed-optimizer (ZeRO-2): 9GB weights + 9GB grad = 18GB/rank. Very safe.
export TP_SIZE="${PATCHEVAL_TP_SIZE:-2}" PP_SIZE="${PATCHEVAL_PP_SIZE:-1}" CP_SIZE="${PATCHEVAL_CP_SIZE:-1}" EP_SIZE=4 ETP_SIZE=1
export RECOMPUTE_GRANULARITY="${RECOMPUTE_GRANULARITY:-full}"
export RECOMPUTE_METHOD="${RECOMPUTE_METHOD:-uniform}"
export RECOMPUTE_NUM_LAYERS="${RECOMPUTE_NUM_LAYERS:-1}"
export ATTENTION_BACKEND="${ATTENTION_BACKEND:-flash}"
export MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-8192}"
export TRAJ_TRUNCATION_MAX_SEQ_LEN="${TRAJ_TRUNCATION_MAX_SEQ_LEN:-0}"
# GDN packed-seq monkey-patch (qwen3_5 arch uses GDN).
export PYTHONPATH="${REPO_ROOT}/rl/patches${PYTHONPATH:+:${PYTHONPATH}}"
export USE_DYNAMIC_BATCH_SIZE="${USE_DYNAMIC_BATCH_SIZE:-true}"
export CALCULATE_PER_TOKEN_LOSS="${CALCULATE_PER_TOKEN_LOSS:-true}"
export ADVANTAGE_ESTIMATOR="${ADVANTAGE_ESTIMATOR:-ppo}"
source "${SCRIPT_DIR}/ppo_config.sh"
export DAPO_filter="${PATCHEVAL_DAPO_FILTER:-false}"
export LR="${LR:-1e-6}"
export OPTIMIZER="${OPTIMIZER:-adam}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
export ADAM_BETA1="${ADAM_BETA1:-0.9}"
export ADAM_BETA2="${ADAM_BETA2:-0.98}"
# Non-colocate: training + inference on separate GPUs.
# Training: 16 GPUs (2 machines, TP=2 x PP=1 x CP=1 x EP=4 -> DP=2)
# Rollout: 8 GPUs (1 machine, 4 engines x 2 GPUs each)
# No release/resume memory cycle -> no mamba state corruption -> no flush_cache_fix needed.
export SLIME_COLOCATE="${SLIME_COLOCATE:-false}"
# 35B optimizer states too large for GPU (~210GB/replica) -> CPU offload mandatory.
export OPTIMIZER_CPU_OFFLOAD="${OPTIMIZER_CPU_OFFLOAD:-true}"
export USE_WANDB="${USE_WANDB:-true}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-slime}"
export WANDB_GROUP="${WANDB_GROUP:-patcheval_qwen3_6_35b}"
# SGLang on dedicated rollout GPUs. 35B-A3B MoE: TP=2 shards experts across 2 GPUs.
# mem_fraction=0.8 (matching official MoE configs: qwen3-next-80B uses 0.8, 27B uses 0.75).
# 0.9 left only 6.94GB free -> too tight for multi-turn agent KV cache.
export SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.8}"
export SGLANG_ATTENTION_BACKEND="${SGLANG_ATTENTION_BACKEND:-fa3}"
export SGLANG_MAMBA_SCHEDULER_STRATEGY="${SGLANG_MAMBA_SCHEDULER_STRATEGY:-extra_buffer}"
# EAGLE speculative decoding: DISABLED for 35B-A3B — this model has no MTP draft head
# (SFT script has --mtp-num-layers commented out). EAGLE without MTP hangs at first
# prefill. Re-enable only if a compatible draft checkpoint is available.
# export SGLANG_SPECULATIVE_ALGORITHM="${SGLANG_SPECULATIVE_ALGORITHM:-EAGLE}"
# export SGLANG_SPECULATIVE_NUM_STEPS="${SGLANG_SPECULATIVE_NUM_STEPS:-3}"
# export SGLANG_SPECULATIVE_EAGLE_TOPK="${SGLANG_SPECULATIVE_EAGLE_TOPK:-1}"
# export SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS="${SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS:-4}"
export SGLANG_LOG_LEVEL="${SGLANG_LOG_LEVEL:-info}"
export SGLANG_LOG_LEVEL_HTTP="${SGLANG_LOG_LEVEL_HTTP:-error}"
# Multi-node: when SKIP_RAY_START=true (reusing pre-started Ray cluster),
# MUST set CLEANUP_BEFORE_RUN=false, otherwise run_slime_generator.sh kills
# the cluster (ray stop --force + pkill -9 ray) before submitting the job.
if [[ "${SKIP_RAY_START:-false}" == "true" || "${SKIP_RAY_START:-false}" == "1" ]]; then
  export CLEANUP_BEFORE_RUN="${CLEANUP_BEFORE_RUN:-false}"
else
  export CLEANUP_BEFORE_RUN="${CLEANUP_BEFORE_RUN:-true}"
fi
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTHONUNBUFFERED=1

# =============================================================================
# Infrastructure defaults (inlined, same as env.rjob.sh / env.rjob.qwen3_5_9b.sh)
# =============================================================================
export PYTHON_BIN="${PYTHON_BIN:-python3}"
export RAY_BIN="${RAY_BIN:-ray}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:8265}"
export RAY_PORT="${RAY_PORT:-}"
export KILL_PYTHON_BEFORE_RUN="${KILL_PYTHON_BEFORE_RUN:-false}"

export SAVE_INTERVAL="${SAVE_INTERVAL:-20}"
export MODEL_ARGS_EXTRA="${MODEL_ARGS_EXTRA:-}"
export CUSTOM_REWARD_POST_PROCESS_PATH="${CUSTOM_REWARD_POST_PROCESS_PATH:-}"
export SGLANG_LOGGING_CONFIG_PATH="${SGLANG_LOGGING_CONFIG_PATH:-}"

export LR_DECAY_STYLE="${LR_DECAY_STYLE:-constant}"
export ENTROPY_COEF="${ENTROPY_COEF:-0.00}"
export EPS_CLIP="${EPS_CLIP:-0.2}"
export EPS_CLIP_HIGH="${EPS_CLIP_HIGH:-0.2}"
export USE_DYNAMIC_GLOBAL_BATCH_SIZE="${USE_DYNAMIC_GLOBAL_BATCH_SIZE:-false}"

export WANDB_TEAM="${WANDB_TEAM:-}"
export WANDB_ALWAYS_USE_TRAIN_STEP="${WANDB_ALWAYS_USE_TRAIN_STEP:-false}"

export SGLANG_CUDA_GRAPH_BS="${SGLANG_CUDA_GRAPH_BS:-1 2 4 8 16 32}"
export SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-64}"
export SGLANG_SCHEDULE_CONSERVATIVENESS="${SGLANG_SCHEDULE_CONSERVATIVENESS:-}"
export SGLANG_CHUNKED_PREFILL_SIZE="${SGLANG_CHUNKED_PREFILL_SIZE:-8192}"
export SGLANG_ENABLE_MIXED_CHUNK="${SGLANG_ENABLE_MIXED_CHUNK:-false}"

export LLM_TOP_P="${LLM_TOP_P:-1.0}"
export LLM_PROXY_ENABLE_CONSOLE_LOG="${LLM_PROXY_ENABLE_CONSOLE_LOG:-0}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${AIEVOBOX_LLM_MAX_CONCURRENCY:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_PROXY_WORKERS="${AIEVOBOX_LLM_PROXY_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_LLM_STARTUP_JITTER_S="${AIEVOBOX_LLM_STARTUP_JITTER_S:-0}"
export AIEVOBOX_TRAININFO_WORKERS="${AIEVOBOX_TRAININFO_WORKERS:-${AIEVOBOX_POOL_SIZE}}"
export AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE="${AIEVOBOX_SQLITE_BULK_INSERT_BATCH_SIZE:-256}"
export AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S="${AIEVOBOX_SQLITE_BULK_INSERT_PAUSE_S:-0.01}"
export AIEVOBOX_BUFFER_INCOMPLETE_GROUP_TTL_SECONDS="${AIEVOBOX_BUFFER_INCOMPLETE_GROUP_TTL_SECONDS:-1800}"
export ROLLBUF_HOST="${ROLLBUF_HOST:-${BUFFER_SERVER_HOST}}"
export ROLLBUF_PORT="${ROLLBUF_PORT:-${BUFFER_SERVER_PORT}}"

export SLIME_ROLLBUF_RESTART_TRAINING="${SLIME_ROLLBUF_RESTART_TRAINING:-True}"
export SLIME_N_SAMPLES_PER_PROMPT="${SLIME_N_SAMPLES_PER_PROMPT:-${RL_GROUP_SIZE}}"
export RL_OFF_BY_N="${RL_OFF_BY_N:-3}"
export RL_OVERSAMPLE="${PATCHEVAL_OVERSAMPLE:-4}"

export AIEVOBOX_MESSAGE_CUT="${AIEVOBOX_MESSAGE_CUT:-0}"
export AIEVOBOC_MULTIPLIER="${AIEVOBOC_MULTIPLIER:-1.2}"

# Non-colocate -> expandable_segments OK (no torch_memory_saver conflict).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
