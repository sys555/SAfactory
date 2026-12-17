#!/usr/bin/env bash
set -euo pipefail

PPO_PREFLIGHT_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
ENV_FILE="${1:?usage: preflight.sh ENV_FILE [--check-opponent]}"
CHECK_OPPONENT="${2:-}"
DEFER_CRITIC_CHECK="${2:-}"
if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing environment file: ${ENV_FILE}" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "${ENV_FILE}"

fail() {
  echo "PREFLIGHT FAILED: $*" >&2
  exit 1
}

[[ "${ADVANTAGE_ESTIMATOR}" == ppo ]] || fail "advantage estimator is not PPO"
[[ "${USE_KL_LOSS}" == false ]] || fail "KL loss must be disabled"
python3 - "${KL_COEF}" "${KL_LOSS_COEF}" <<'PY' || fail "KL must use a non-negative reward coefficient and zero loss coefficient"
import math
import sys

reward_coef, loss_coef = map(float, sys.argv[1:])
if not math.isfinite(reward_coef) or reward_coef < 0:
    raise SystemExit(1)
if not math.isfinite(loss_coef) or loss_coef != 0:
    raise SystemExit(1)
PY
if python3 - "${KL_COEF}" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) > 0 else 1)
PY
then
  [[ -n "${REF_LOAD_DIR:-}" ]] || fail "reward KL requires a reference checkpoint"
fi
[[ -n "${PPO_CRITIC_LOAD_DIR}" && -n "${PPO_CRITIC_SAVE_DIR}" ]] || fail "critic paths are missing"
[[ "${PPO_CRITIC_LOAD_DIR}" != "${PPO_CRITIC_SAVE_DIR}" ]] || fail "critic load/save paths must differ"
[[ "${LLM_TOP_P}" == 1.0 && "${SLIME_ROLLOUT_TOP_P}" == 1.0 ]] || \
  fail "PPO old-log-probability recompute requires rollout and trainer top-p=1.0"
[[ "${WANDB_RANDOM_SUFFIX:-}" == false ]] || \
  fail "W&B random suffix must be disabled because the training image lacks wandb.util.generate_id"
if [[ "${PPO_USE_MEGATRON_ROLE_CONFIG:-false}" == true ]]; then
  [[ -f "${MEGATRON_CONFIG_PATH:-}" ]] || \
    fail "Megatron PPO role config is missing: ${MEGATRON_CONFIG_PATH:-<unset>}"
  python3 "${PPO_PREFLIGHT_SCRIPT_DIR}/render_megatron_ppo_config.py" \
    --check \
    --output "${MEGATRON_CONFIG_PATH}" \
    --actor-load "${LOAD_DIR}" \
    --actor-save "${SAVE_DIR}" \
    --actor-lr "${LR}" \
    --critic-load "${PPO_CRITIC_LOAD_DIR}" \
    --critic-save "${PPO_CRITIC_SAVE_DIR}" \
    --critic-lr "${PPO_CRITIC_LR}" \
    --critic-lr-warmup-iters "${PPO_CRITIC_LR_WARMUP_ITERS}" || \
    fail "Megatron PPO role config does not match the campaign settings"
fi

if [[ "${PPO_SCHEDULE_STAGE}" == coding-agent-* ]]; then
  split_tool="${AIEVOBOX_ROOT}/env/coding_agent/prepare_swe_smith_dataset.py"
  [[ -f "${split_tool}" ]] || fail "SWE-Smith split tool is missing: ${split_tool}"
  [[ -f "${PPO_DATASET_SPLIT_MANIFEST:-}" ]] || \
    fail "SWE-Smith split manifest is missing: ${PPO_DATASET_SPLIT_MANIFEST:-<unset>}"
  [[ -f "${PPO_VALIDATION_CONFIG:-}" ]] || \
    fail "SWE-Smith validation config is missing: ${PPO_VALIDATION_CONFIG:-<unset>}"
  python "${split_tool}" verify \
    --manifest "${PPO_DATASET_SPLIT_MANIFEST}" \
    --training-config "${AIEVOBOX_AGENT_CONFIG}" || \
    fail "SWE-Smith train/validation split verification failed"
fi

actor_gpus=$((ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE))
critic_gpus=$((CRITIC_NUM_NODES * CRITIC_NUM_GPUS_PER_NODE))
train_gpus=$((actor_gpus + critic_gpus))
physical_train_gpus="${PPO_PHYSICAL_TRAIN_GPUS:-${train_gpus}}"
physical_rollout_gpus="${PPO_PHYSICAL_ROLLOUT_GPUS:-${ROLLOUT_NUM_GPUS}}"
[[ "${actor_gpus}" -eq "${PPO_SCHEDULE_ACTOR_GPUS}" ]] || \
  fail "actor GPUs=${actor_gpus}, schedule=${PPO_SCHEDULE_ACTOR_GPUS}"
[[ "${critic_gpus}" -eq "${PPO_SCHEDULE_CRITIC_GPUS}" ]] || \
  fail "critic GPUs=${critic_gpus}, schedule=${PPO_SCHEDULE_CRITIC_GPUS}"
[[ "${train_gpus}" -eq "${PPO_SCHEDULE_TRAIN_GPUS}" ]] || \
  fail "actor+critic GPUs=${train_gpus}, schedule=${PPO_SCHEDULE_TRAIN_GPUS}"
(( physical_train_gpus >= actor_gpus && physical_train_gpus <= train_gpus )) || \
  fail "physical training GPUs=${physical_train_gpus} must cover actor=${actor_gpus} without exceeding logical actor+critic=${train_gpus}"
[[ "${ROLLOUT_NUM_GPUS}" -eq "${PPO_SCHEDULE_ROLLOUT_GPUS}" ]] || \
  fail "rollout GPUs=${ROLLOUT_NUM_GPUS}, schedule=${PPO_SCHEDULE_ROLLOUT_GPUS}"
[[ "${physical_rollout_gpus}" -eq "${ROLLOUT_NUM_GPUS}" ]] || \
  fail "physical rollout GPUs=${physical_rollout_gpus}, configured rollout=${ROLLOUT_NUM_GPUS}"

total_gpus=$((physical_train_gpus + physical_rollout_gpus + PPO_SCHEDULE_EXTERNAL_GPUS))
[[ "${total_gpus}" -eq "${PPO_SCHEDULE_TOTAL_GPUS}" ]] || \
  fail "computed GPUs=${total_gpus}, schedule=${PPO_SCHEDULE_TOTAL_GPUS}"

(( ${NUM_STEPS_PER_ROLLOUT:-0} > 0 )) || \
  fail "NUM_STEPS_PER_ROLLOUT must be positive"
(( ${NUM_ROLLOUT:-0} > 0 )) || \
  fail "NUM_ROLLOUT must be positive"
total_optimizer_steps=$((NUM_ROLLOUT * NUM_STEPS_PER_ROLLOUT))
(( ${PPO_CRITIC_LR_WARMUP_ITERS:-0} >= 0 )) || \
  fail "critic LR warmup must be non-negative"
(( PPO_CRITIC_LR_WARMUP_ITERS < total_optimizer_steps )) || \
  fail "critic LR warmup ${PPO_CRITIC_LR_WARMUP_ITERS} must be less than total optimizer steps ${total_optimizer_steps}"
rollout_trajectories=$((RL_ROLLOUT_GROUP_BATCH_SIZE * RL_GROUP_SIZE))
train_trajectories=$((RL_GLOBAL_BATCH_SIZE * NUM_STEPS_PER_ROLLOUT))
[[ "${rollout_trajectories}" -eq "${train_trajectories}" ]] || \
  fail "prompts-per-rollout x samples-per-prompt must equal global batch x steps-per-rollout"

model_parallel=$((TP_SIZE * PP_SIZE * CP_SIZE))
(( actor_gpus % model_parallel == 0 )) || \
  fail "${actor_gpus} actor GPUs are not divisible by model parallel size ${model_parallel}"
(( critic_gpus % model_parallel == 0 )) || \
  fail "${critic_gpus} critic GPUs are not divisible by model parallel size ${model_parallel}"
actor_dp=$((actor_gpus / model_parallel))
critic_dp=$((critic_gpus / model_parallel))
(( RL_GLOBAL_BATCH_SIZE % actor_dp == 0 )) || \
  fail "global batch ${RL_GLOBAL_BATCH_SIZE} is not divisible by actor DP ${actor_dp}"
(( RL_GLOBAL_BATCH_SIZE % critic_dp == 0 )) || \
  fail "global batch ${RL_GLOBAL_BATCH_SIZE} is not divisible by critic DP ${critic_dp}"
(( ROLLOUT_NUM_GPUS % ROLLOUT_NUM_GPUS_PER_ENGINE == 0 )) || \
  fail "rollout GPUs must be divisible by GPUs per engine"
if [[ -n "${PPO_GPU_NODE_COUNT:-}" || -n "${PPO_GPUS_PER_NODE:-}" ]]; then
  (( ${PPO_GPU_NODE_COUNT:-0} > 0 && ${PPO_GPUS_PER_NODE:-0} > 0 )) || \
    fail "PPO_GPU_NODE_COUNT and PPO_GPUS_PER_NODE must both be positive"
  (( physical_train_gpus % PPO_GPUS_PER_NODE == 0 )) || \
    fail "physical training GPUs must occupy whole GPU nodes"
  (( physical_rollout_gpus % PPO_GPUS_PER_NODE == 0 )) || \
    fail "physical rollout GPUs must occupy whole GPU nodes"
  [[ $((physical_train_gpus + physical_rollout_gpus)) -eq $((PPO_GPU_NODE_COUNT * PPO_GPUS_PER_NODE)) ]] || \
    fail "training+rollout physical GPUs must cover every RJob GPU node"
fi

[[ -d "${LOAD_DIR}" ]] || fail "actor load directory does not exist: ${LOAD_DIR}"
if [[ "${DEFER_CRITIC_CHECK}" != --defer-critic-check ]]; then
  [[ -d "${PPO_CRITIC_LOAD_DIR}" ]] || fail "critic load directory does not exist: ${PPO_CRITIC_LOAD_DIR}"
fi
if [[ "${MEGATRON_TO_HF_MODE}" != bridge ]]; then
  [[ -f "${LOAD_DIR}/latest_checkpointed_iteration.txt" ]] || \
    fail "actor load directory is not a Megatron checkpoint: ${LOAD_DIR}"
  if [[ "${DEFER_CRITIC_CHECK}" != --defer-critic-check ]]; then
    [[ -f "${PPO_CRITIC_LOAD_DIR}/latest_checkpointed_iteration.txt" ]] || \
      fail "critic load directory is not a Megatron checkpoint: ${PPO_CRITIC_LOAD_DIR}"
  fi
fi

if [[ "${CHECK_OPPONENT}" == --check-opponent ]]; then
  [[ -n "${RL_OPPONENT_BASE_URL:-}" ]] || fail "RL_OPPONENT_BASE_URL is empty"
  curl -fsS --max-time 10 "${RL_OPPONENT_BASE_URL%/}/models" >/dev/null || \
    fail "frozen opponent endpoint is not healthy: ${RL_OPPONENT_BASE_URL}"
fi

cat <<EOF
PPO campaign preflight passed
  stage:            ${PPO_SCHEDULE_STAGE}
  actor:            ${actor_gpus} GPUs (DP=${actor_dp})
  critic:           ${critic_gpus} GPUs (DP=${critic_dp})
  physical training:${physical_train_gpus} GPUs
  rollout:          ${physical_rollout_gpus} GPUs
  external/frozen:  ${PPO_SCHEDULE_EXTERNAL_GPUS} GPUs
  scheduled total:  ${total_gpus} GPUs
  rollout batch:    ${RL_ROLLOUT_GROUP_BATCH_SIZE} tasks x ${RL_GROUP_SIZE} trajectories = ${rollout_trajectories}
  train batch:      ${RL_GLOBAL_BATCH_SIZE} trajectories x ${NUM_STEPS_PER_ROLLOUT} steps
  optimizer steps:  ${total_optimizer_steps} total, ${PPO_CRITIC_LR_WARMUP_ITERS} critic warmup
  actor load/save:  ${LOAD_DIR} -> ${SAVE_DIR}
  critic load/save: ${PPO_CRITIC_LOAD_DIR} -> ${PPO_CRITIC_SAVE_DIR}
EOF
if [[ "${PPO_SCHEDULE_STAGE}" == coding-agent-* ]]; then
  cat <<EOF
  split manifest:   ${PPO_DATASET_SPLIT_MANIFEST}
  train config:     ${AIEVOBOX_AGENT_CONFIG}
  validation config:${PPO_VALIDATION_CONFIG}
EOF
fi
