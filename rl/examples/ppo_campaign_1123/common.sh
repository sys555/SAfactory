#!/usr/bin/env bash

# Shared classic-PPO settings for the 2026-11-23 training campaign.

configure_campaign_ppo() {
  : "${PPO_CRITIC_LOAD_DIR:?set PPO_CRITIC_LOAD_DIR before configure_campaign_ppo}"
  : "${PPO_CRITIC_SAVE_DIR:?set PPO_CRITIC_SAVE_DIR before configure_campaign_ppo}"

  export ADVANTAGE_ESTIMATOR=ppo
  export PPO_GAMMA="${PPO_GAMMA:-1.0}"
  export PPO_LAMBD="${PPO_LAMBD:-1.0}"
  export PPO_VALUE_CLIP="${PPO_VALUE_CLIP:-0.2}"
  # Slime rollout ids start at 1 and enable actor training when
  # rollout_id >= num_critic_only_steps. Use 2 for one critic-only rollout.
  export PPO_NUM_CRITIC_ONLY_STEPS="${PPO_NUM_CRITIC_ONLY_STEPS:-2}"
  export PPO_NORMALIZE_ADVANTAGES="${PPO_NORMALIZE_ADVANTAGES:-false}"
  export PPO_CRITIC_LR="${PPO_CRITIC_LR:-1e-6}"
  export PPO_CRITIC_LR_WARMUP_ITERS="${PPO_CRITIC_LR_WARMUP_ITERS:-20}"
  # Slime v0.4 configures PPO actor/critic differences through a role YAML.
  # Legacy --critic-* flags are accepted by the shell launcher but discarded
  # by Slime's argument parser.
  export PPO_USE_MEGATRON_ROLE_CONFIG="${PPO_USE_MEGATRON_ROLE_CONFIG:-true}"

  export LR="${PPO_ACTOR_LR:-5e-7}"
  export EPS_CLIP="${PPO_CLIP_LOW:-0.2}"
  export EPS_CLIP_HIGH="${PPO_CLIP_HIGH:-0.28}"
  export WEIGHT_DECAY="${PPO_WEIGHT_DECAY:-0.01}"
  export CALCULATE_PER_TOKEN_LOSS=false
  export DAPO_filter=false

  # The executable verifier is the reward model. Keep the reward in [0, 1]
  # and do not add a reference-model KL term.
  export CUSTOM_REWARD_POST_PROCESS_PATH="rl.examples.ppo_campaign_1123.reward.scale_verifier_reward_for_ppo"
  export REF_LOAD_DIR=""
  export USE_KL_LOSS=false
  export KL_LOSS_COEF=0.0
  export KL_COEF=0.0
  export ENTROPY_COEF=0.0

  # The training image's W&B package does not expose the legacy
  # wandb.util.generate_id helper used by Slime's random group suffix.
  export WANDB_RANDOM_SUFFIX=false

  # SAfactory does not retain the per-token top-p nucleus metadata needed to
  # replay truncated sampling in Megatron. Use the full distribution in both
  # the rollout proxy and the trainer's old-log-probability forward.
  export LLM_TOP_P=1.0
  export SLIME_ROLLOUT_TOP_P=1.0

  # SAfactory's current-policy version is one behind the generator version.
  export RL_OFF_BY_N="${RL_OFF_BY_N:-1}"

}

