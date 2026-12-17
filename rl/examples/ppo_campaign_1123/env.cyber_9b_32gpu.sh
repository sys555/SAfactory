#!/usr/bin/env bash

# CyberArena requires task_type=cyber_arena instead of default 'math'
# Force override, do not use default fallback
export ROLLOUT_TASK_TYPE=cyber_arena

PPO_CAMPAIGN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PPO_CAMPAIGN_REPO_ROOT="$(cd -- "${PPO_CAMPAIGN_DIR}/../../.." &>/dev/null && pwd)"
QWEN_SCHEDULE_DIR="${PPO_CAMPAIGN_REPO_ROOT}/rl/examples/cyber_arena_qwen_schedule"
RUN_ID="${PPO_RUN_ID:-cyber-9b-ppo-4arena}"
OUTPUT_ROOT="${PPO_OUTPUT_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model}"
DUAL_POLICY_PPO="${SAFACTORY_DUAL_POLICY_PPO:-false}"
POLICY_ID="${SAFACTORY_POLICY_ID:-learner}"

if [[ "${DUAL_POLICY_PPO}" == true ]]; then
  case "${POLICY_ID}" in
    learner)
      POLICY_MODEL=cyber-learner
      PEER_POLICY_ID=opponent
      PEER_MODEL=cyber-opponent
      ;;
    opponent)
      POLICY_MODEL=cyber-opponent
      PEER_POLICY_ID=learner
      PEER_MODEL=cyber-learner
      ;;
    *)
      echo "SAFACTORY_POLICY_ID must be learner or opponent" >&2
      return 1 2>/dev/null || exit 1
      ;;
  esac
  export SAFACTORY_POLICY_MODEL="${POLICY_MODEL}"
  export SAFACTORY_DUAL_POLICY_PEER_ID="${PEER_POLICY_ID}"
  export AIEVOBOX_JOB_SESSION="${RUN_ID}"
  export SAFACTORY_DUAL_POLICY_COORD_ROOT="${PPO_COORD_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/ppo-campaign-1123/.coord}/${RUN_ID}/dual-policy"
fi

: "${RL_OPPONENT_BASE_URL:?the combined RJob must publish its frozen opponent endpoint}"
: "${CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL:?set the public Sandbox Gateway /v1/sessions URL}"

export CYBER_ARENA_RUNTIME_MODE=sandbox
export CYBER_ARENA_CONFIG="${PPO_CAMPAIGN_DIR}/cyber_arena_rl_config.yaml"
export CYBER_ARENA_SANDBOX_CONFIG="${PPO_CAMPAIGN_DIR}/config.cyber_9b_ppo.sandbox.yaml"
export CYBER_ARENA_START_CONFIG="${PPO_CAMPAIGN_DIR}/cyber_arena_ppo_start.sandbox.yaml"
export CYBER_ARENA_SANDBOX_POOL_SIZE="${CYBER_PPO_SANDBOX_CONCURRENCY:-24}"
export CYBER_ARENA_SANDBOX_MAX_WORKERS="${CYBER_PPO_SANDBOX_CONCURRENCY:-24}"
export CYBER_ARENA_LLM_MAX_CONCURRENCY="${CYBER_PPO_SANDBOX_CONCURRENCY:-24}"

# AIEVOBOX configuration for Sandbox rollout
export AIEVOBOX_GATEWAY_BASE_URL="${CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL%/}"
if [[ "${DUAL_POLICY_PPO}" == true && "${POLICY_ID}" == opponent ]]; then
  export AIEVOBOX_GATEWAY_AUTOSTART="0"
  export SAFACTORY_BUFFER_CONSUMER_ONLY=true
else
  export AIEVOBOX_GATEWAY_AUTOSTART="1"
  export SAFACTORY_BUFFER_CONSUMER_ONLY=false
fi
export AIEVOBOX_POOL_SIZE="${CYBER_ARENA_SANDBOX_POOL_SIZE}"
export AIEVOBOX_MAX_WORKERS="${CYBER_ARENA_SANDBOX_MAX_WORKERS}"
export AIEVOBOX_EPISODE_START_WAVE_SIZE="${CYBER_PPO_EPISODE_START_WAVE_SIZE:-4}"
export AIEVOBOX_EPISODE_START_WAVE_INTERVAL_S="${CYBER_PPO_EPISODE_START_WAVE_INTERVAL_S:-60}"
export AIEVOBOX_LLM_MAX_CONCURRENCY="${CYBER_ARENA_LLM_MAX_CONCURRENCY}"
export AIEVOBOX_LLM_PROXY_WORKERS="${CYBER_ARENA_LLM_MAX_CONCURRENCY}"
export AIEVOBOX_TRAININFO_WORKERS="${CYBER_ARENA_SANDBOX_MAX_WORKERS}"
export AIEVOBOX_POOL_MULTIPLIER="1"
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${CYBER_ARENA_GATEWAY_READY_TIMEOUT_S:-3600}"
export AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S="${CYBER_ARENA_GATEWAY_POLL_INTERVAL_S:-5}"
export AIEVOBOX_GATEWAY_MAX_STEPS="${CYBER_ARENA_GATEWAY_MAX_STEPS:-64}"
# Qwen3.5 obeys Octagon's trivial readiness instruction unreliably when the
# OpenCode request leaves tool choice on auto.  Force only that exact pre-game
# probe at the Gateway; live arena requests remain autonomous.
export GATEWAY_FORCE_CYBERARENA_READINESS_TOOL_CHOICE=true

CYBER_STAGE_NAME=qwen35_9b_ppo_4arena
# The shared stage helper accounts for actor, rollout, and frozen-opponent GPUs.
# The PPO critic is added below, making the complete combined budget 32 GPUs.
if [[ "${DUAL_POLICY_PPO}" == true ]]; then
  CYBER_EXPECTED_TOTAL_GPUS=16
  CYBER_OPPONENT_RESERVED_GPUS=0
else
  CYBER_EXPECTED_TOTAL_GPUS=24
  CYBER_OPPONENT_RESERVED_GPUS=8
fi
CYBER_CONFIG_FILE=cyber_arena_rl_config.yaml
CYBER_LEARNER_MODEL="${POLICY_MODEL:-cyber-learner}"
CYBER_OPPONENT_MODEL="${PEER_MODEL:-cyber-opponent}"
CYBER_ACTOR_NUM_NODES=1
CYBER_ACTOR_GPUS_PER_NODE=8
CYBER_ROLLOUT_GPUS=8
CYBER_ROLLOUT_GPUS_PER_ENGINE=1
CYBER_TP_SIZE=4
CYBER_PP_SIZE=1
CYBER_CP_SIZE=1
CYBER_OPTIMIZER_CPU_OFFLOAD=true
CYBER_HF_CKPT_DEFAULT=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a
CYBER_LOAD_DEFAULT=/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.5-9B_megatron
CYBER_MODEL_SCRIPT_DEFAULT=/root/slime/scripts/models/qwen3.5-9B.sh
CYBER_MODEL_ARGS_EXTRA_DEFAULT="--transformer-impl transformer_engine --use-distributed-optimizer"

# shellcheck disable=SC1091
source "${QWEN_SCHEDULE_DIR}/env_common.sh"

export AIEVOBOX_EXAMPLE_NAME="cyber_arena_qwen35_9b_ppo_4arena"
export AIEVOBOX_DB_URL="${CYBER_PPO_DB_URL:-sqlite:////mnt/shared-storage-user/evobox-share/leishanzhe/cyber-arena-training/db/${RUN_ID}.db}"
export AIEVOBOX_ROLLOUT_CONTROL_TIMEOUT_S="${CYBER_PPO_ROLLOUT_CONTROL_TIMEOUT_S:-600}"
export AIEVOBOX_ROLLOUT_POLL_TIMEOUT_S="${CYBER_PPO_ROLLOUT_POLL_TIMEOUT_S:-8}"
export AIEVOBOX_ROLLOUT_FETCH_INTERVAL_S="${CYBER_PPO_ROLLOUT_FETCH_INTERVAL_S:-1}"

# PPO collects eight independent prompts, one learner trajectory per prompt.
# The pool is larger so up to sixteen Sandbox episodes can be prepared/run.
export RL_GROUP_SIZE=1
export RL_ROLLOUT_GROUP_BATCH_SIZE=8
export SLIME_ROLLOUT_BATCH_SIZE=8
export RL_GLOBAL_BATCH_SIZE=8
export SLIME_GLOBAL_BATCH_SIZE=8
export SLIME_N_SAMPLES_PER_PROMPT=1
export ROLLOUT_NUM_PROCESS="${CYBER_PPO_SANDBOX_CONCURRENCY:-24}"
export NUM_STEPS_PER_ROLLOUT=1
export RL_OVERSAMPLE=0
# Permit trajectories generated by up to three preceding policy versions.
export RL_OFF_BY_N="${CYBER_PPO_OFF_BY_N:-3}"

export LOAD_DIR="${CYBER_PPO_9B_ACTOR_LOAD_DIR:-${CYBER_LOAD_DEFAULT}}"
if [[ "${DUAL_POLICY_PPO}" == true ]]; then
  POLICY_OUTPUT_ROOT="${OUTPUT_ROOT}/${RUN_ID}/${POLICY_ID}"
else
  POLICY_OUTPUT_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
fi
export SAVE_DIR="${CYBER_PPO_9B_ACTOR_SAVE_DIR:-${POLICY_OUTPUT_ROOT}/actor}"
export CRITIC_NUM_NODES=1
export CRITIC_NUM_GPUS_PER_NODE=8
export PPO_CRITIC_LOAD_DIR="${CYBER_PPO_9B_CRITIC_LOAD_DIR:-${LOAD_DIR}}"
export PPO_CRITIC_SAVE_DIR="${CYBER_PPO_9B_CRITIC_SAVE_DIR:-${POLICY_OUTPUT_ROOT}/critic}"
export NUM_ROLLOUT="${CYBER_PPO_9B_NUM_ROLLOUT:-64}"
export SAVE_INTERVAL="${CYBER_PPO_SAVE_INTERVAL:-60}"
if [[ "${DUAL_POLICY_PPO}" == true ]]; then
  export WANDB_GROUP="${CYBER_PPO_WANDB_GROUP:-${RUN_ID}-${POLICY_ID}}"
  export LOG_ROOT="${CYBER_PPO_LOG_ROOT:-${PPO_CAMPAIGN_REPO_ROOT}/logs/${RUN_ID}/${POLICY_ID}}"
else
  export WANDB_GROUP="${CYBER_PPO_WANDB_GROUP:-${RUN_ID}}"
  export LOG_ROOT="${CYBER_PPO_LOG_ROOT:-${PPO_CAMPAIGN_REPO_ROOT}/logs/${RUN_ID}}"
fi

export PPO_SCHEDULE_STAGE=cyber-9b-32gpu
export PPO_SCHEDULE_ACTOR_GPUS=8
export PPO_SCHEDULE_CRITIC_GPUS=8
export PPO_SCHEDULE_TRAIN_GPUS=16
export PPO_PHYSICAL_TRAIN_GPUS=16
export PPO_SCHEDULE_ROLLOUT_GPUS=8
export PPO_PHYSICAL_ROLLOUT_GPUS=8
if [[ "${DUAL_POLICY_PPO}" == true ]]; then
  export PPO_SCHEDULE_EXTERNAL_GPUS=0
  export PPO_SCHEDULE_TOTAL_GPUS=16
  export PPO_GPU_NODE_COUNT=2
  export PPO_PHYSICAL_TRAIN_GPUS=8
  export PPO_PLACEMENT_ROLES="policy-${POLICY_ID}-train:8,policy-${POLICY_ID}-rollout:8"
  export PPO_TOPOLOGY_REQUIRE_CLUSTER_COVERAGE=false
else
  export PPO_SCHEDULE_EXTERNAL_GPUS=8
  export PPO_SCHEDULE_TOTAL_GPUS=32
  export PPO_GPU_NODE_COUNT=3
fi
export PPO_GPUS_PER_NODE=8

# Separate Actor and Rollout serving clusters to avoid port conflicts
export SLIME_COLOCATE=false

# shellcheck disable=SC1091
source "${PPO_CAMPAIGN_DIR}/common.sh"
configure_campaign_ppo

export PPO_CRITIC_LR_WARMUP_ITERS="${CYBER_PPO_9B_CRITIC_LR_WARMUP_ITERS:-4}"
export SAFACTORY_RL_PATCHES="force_log_probs_recompute,pynvml_compat,exclusive_gpu_topology"
export ROLLOUT_MAX_RESPONSE_LEN="${CYBER_PPO_ROLLOUT_MAX_RESPONSE_LEN:-8192}"

mkdir -p "${SAVE_DIR}" "${PPO_CRITIC_SAVE_DIR}" "${WANDB_DIR}" "${LOG_ROOT}" \
  "$(dirname -- "${AIEVOBOX_DB_URL#sqlite:///}")"
