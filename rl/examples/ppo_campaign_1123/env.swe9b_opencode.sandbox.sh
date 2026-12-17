#!/usr/bin/env bash
# Separate opt-in recipe. Sourcing it prepares settings; it does not submit jobs.
PPO_OPENCODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
export PPO_ENV_FILE="${PPO_OPENCODE_DIR}/env.swe9b_opencode.sandbox.sh"
export PPO_RUN_ID="${PPO_RUN_ID:-$(date +%Y%m%d-%H%M%S)-swe9b-opencode-offbyn1}"
export CODING_AGENT_SANDBOX_AGENT_START_TEMPLATE="${PPO_OPENCODE_DIR}/coding_agent_9b_start.swe_direct.opencode.sandbox.yaml"
export CODING_AGENT_SANDBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-233}"
export CODING_AGENT_SANDBOX_STARTUP_CONCURRENCY="${CODING_AGENT_SANDBOX_STARTUP_CONCURRENCY:-5}"
export CODING_AGENT_SANDBOX_MAX_WORKERS="${CODING_AGENT_SANDBOX_MAX_WORKERS:-${CODING_AGENT_SANDBOX_POOL_SIZE}}"
export CODING_PPO_9B_CANDIDATE_POOL_SIZE="${CODING_PPO_9B_CANDIDATE_POOL_SIZE:-${CODING_AGENT_SANDBOX_POOL_SIZE}}"
export CODING_PPO_9B_ROLLOUT_NUM_GPUS="${CODING_PPO_9B_ROLLOUT_NUM_GPUS:-16}"
export CODING_PPO_9B_NUM_ROLLOUT="${CODING_PPO_9B_NUM_ROLLOUT:-300}"
export CODING_PPO_9B_SAVE_INTERVAL="${CODING_PPO_9B_SAVE_INTERVAL:-60}"
export CODING_PPO_9B_TASKS_PER_BATCH="${CODING_PPO_9B_TASKS_PER_BATCH:-64}"
export CODING_PPO_9B_TRAIN_BATCH_SIZE="${CODING_PPO_9B_TRAIN_BATCH_SIZE:-64}"
export CODING_PPO_9B_OFF_BY_N="${CODING_PPO_9B_OFF_BY_N:-1}"
export CODING_AGENT_SANDBOX_GATEWAY_BASE_URL="${CODING_AGENT_SANDBOX_GATEWAY_BASE_URL:-http://s-20261110152952-mqpjz.ailab-evobox.pjh-service.org.cn/v1/sessions}"
export SAFACTORY_RUNTIME_IMAGE_CACHE_DIR="${SAFACTORY_RUNTIME_IMAGE_CACHE_DIR:-/sandbox-data/results/swe-smith-runtime-image-cache-v1}"
export SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY="${SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY:-false}"
export WANDB_MODE=offline
unset AIEVOBOX_ROLLOUT_STOP_AFTER_BATCH

# A single episode is one training sequence; dynamic microbatching does not
# split an oversized episode. Bound both inference and replay before sourcing
# the shared recipe, including when a parked RJob inherited the old 256K cap.
# Keep these limits aligned with coding_agent_9b_config.opencode.sandbox.yaml.
export LLM_MAX_LENGTH=65536
export ROLLOUT_MAX_RESPONSE_LEN=32768
export CODING_PPO_9B_LOG_PROBS_CHUNK_SIZE=512

# shellcheck disable=SC1091
source "${PPO_OPENCODE_DIR}/env.coding_agent_9b_24gpu.sandbox.sh" || { return 1 2>/dev/null || exit 1; }

# Explicit classic PPO baseline requested on 2026-12-15. Apply after the shared
# recipe so an existing parked RJob cannot restore its previous hyperparameters.
export PPO_ACTOR_LR=1e-6 LR=1e-6
export PPO_CRITIC_LR=1e-6
export PPO_CLIP_LOW=0.2 EPS_CLIP=0.2
export PPO_CLIP_HIGH=0.2 EPS_CLIP_HIGH=0.2
export PPO_GAMMA=1.0 PPO_LAMBD=1.0
export PPO_NORMALIZE_ADVANTAGES=true
export ENTROPY_COEF=0.0
export CODING_PPO_9B_KL_COEF=0.0 KL_COEF=0.0
export USE_KL_LOSS=false KL_LOSS_COEF=0.0
export PPO_WEIGHT_DECAY=0.1 WEIGHT_DECAY=0.1

# SWE already returns success=1/failure=0; the shared 0-10 converter would
# incorrectly reduce a successful task to 0.1 before PPO computes returns.
export CUSTOM_REWARD_POST_PROCESS_PATH=rl.examples.ppo_campaign_1123.reward.preserve_swe_reward_for_ppo

export AIEVOBOX_AGENT_CONFIG="${PPO_OPENCODE_DIR}/coding_agent_9b_config.opencode.sandbox.yaml"
export AIEVOBOX_EXAMPLE_NAME=swe_qwen3_5_9b_ppo_opencode_sandbox
