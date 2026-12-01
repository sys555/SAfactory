#!/usr/bin/env bash
# Shared PPO defaults for the PatchEval Pi rjob environments. Explicit
# PATCHEVAL_* paths continue to take precedence over isolated defaults.
if [[ "${ADVANTAGE_ESTIMATOR}" == "ppo" ]]; then
  export PATCHEVAL_PPO_PREFLIGHT=1
  export AIEVOBOX_DB_URL="${PATCHEVAL_DB_URL:-sqlite:///${AIEVOBOX_ROOT}/rl/examples/patcheval/${AIEVOBOX_EXAMPLE_NAME}_ppo.db}"
  export SAVE_DIR="${PATCHEVAL_SAVE_DIR:-${AIEVOBOX_ROOT}/rl/examples/patcheval/checkpoints/${AIEVOBOX_EXAMPLE_NAME}_ppo_actor}"
  export LOG_ROOT="${PATCHEVAL_LOG_ROOT:-${AIEVOBOX_ROOT}/logs/${AIEVOBOX_EXAMPLE_NAME}_ppo}"
  export WANDB_DIR="${PATCHEVAL_WANDB_DIR:-${AIEVOBOX_ROOT}/rl/examples/patcheval/wandb_logs_ppo}"
  export CRITIC_NUM_NODES="${PATCHEVAL_CRITIC_NUM_NODES:-${ACTOR_NUM_NODES}}"
  export CRITIC_NUM_GPUS_PER_NODE="${PATCHEVAL_CRITIC_NUM_GPUS_PER_NODE:-${ACTOR_NUM_GPUS_PER_NODE}}"
  export PPO_CRITIC_LOAD_DIR="${PATCHEVAL_PPO_CRITIC_LOAD_DIR:-${PPO_CRITIC_LOAD_DIR:-${LOAD_DIR}}}"
  export PPO_CRITIC_SAVE_DIR="${PATCHEVAL_PPO_CRITIC_SAVE_DIR:-${AIEVOBOX_ROOT}/rl/examples/patcheval/checkpoints/${AIEVOBOX_EXAMPLE_NAME}_ppo_critic}"
  export PPO_CRITIC_LR="${PPO_CRITIC_LR:-1e-6}"
  export PPO_GAMMA="${PPO_GAMMA:-1.0}"
  export PPO_LAMBD="${PPO_LAMBD:-1.0}"
  export PPO_VALUE_CLIP="${PPO_VALUE_CLIP:-0.2}"
  export PPO_NUM_CRITIC_ONLY_STEPS="${PPO_NUM_CRITIC_ONLY_STEPS:-2}"
  export PPO_NORMALIZE_ADVANTAGES="${PPO_NORMALIZE_ADVANTAGES:-false}"
  export PPO_CRITIC_LR_WARMUP_ITERS="${PPO_CRITIC_LR_WARMUP_ITERS:-20}"
  export LR="${PPO_ACTOR_LR:-5e-7}"
  export EPS_CLIP="${PPO_CLIP_LOW:-0.2}"
  export EPS_CLIP_HIGH="${PPO_CLIP_HIGH:-0.28}"
  export WEIGHT_DECAY="${PPO_WEIGHT_DECAY:-0.01}"
  export CALCULATE_PER_TOKEN_LOSS=false
  export CUSTOM_REWARD_POST_PROCESS_PATH="rl.examples.patcheval.ppo_reward.scale_verifier_reward_for_ppo"
  export REF_LOAD_DIR="" USE_KL_LOSS=false KL_LOSS_COEF=0.0 KL_COEF=0.0 ENTROPY_COEF=0.0
  export WANDB_RANDOM_SUFFIX=false LLM_TOP_P=1.0 SLIME_ROLLOUT_TOP_P=1.0
fi
