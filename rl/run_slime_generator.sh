#!/usr/bin/env bash

set -euo pipefail

ulimit -n 65536 2>/dev/null || echo "Warning: could not set ulimit -n 65536 (current: $(ulimit -n))"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

ENV_SH="${RL_ENV_SH:-}"
if [[ "${1:-}" == "--env" ]]; then
  if [[ -z "${2:-}" ]]; then
    echo "Usage: $0 [--env /path/to/env.sh]" >&2
    exit 1
  fi
  ENV_SH="$2"
  shift 2
elif [[ $# -gt 0 && "${1}" != -* ]]; then
  ENV_SH="$1"
  shift
fi
if [[ $# -gt 0 ]]; then
  echo "Unexpected argument(s): $*" >&2
  echo "Usage: $0 [--env /path/to/env.sh]" >&2
  exit 1
fi

if [[ -n "${ENV_SH}" ]]; then
  if [[ ! -f "${ENV_SH}" ]]; then
    echo "Missing env file: ${ENV_SH}" >&2
    exit 1
  fi
  source "${ENV_SH}"
elif [[ -z "${AIEVOBOX_ROOT:-}" ]]; then
  echo "No RL env loaded. Source an env.sh first, or run with RL_ENV_SH=/path/to/env.sh." >&2
  echo "Example: RL_ENV_SH=${SCRIPT_DIR}/examples/geo3k_vl/env.sh ${SCRIPT_DIR}/run_slime_generator.sh" >&2
  exit 1
fi

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

require_dir() {
  local path="$1"
  local label="$2"
  if [[ ! -d "${path}" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

is_true() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

if [[ "${PATCHEVAL_PPO_PREFLIGHT:-0}" == 1 && "${ADVANTAGE_ESTIMATOR:-}" == ppo ]]; then
  if [[ -z "${PPO_CRITIC_LOAD_DIR:-}" || ! -f "${PPO_CRITIC_LOAD_DIR}/latest_checkpointed_iteration.txt" ]]; then
    echo "PatchEval PPO requires a Megatron critic load directory with latest_checkpointed_iteration.txt (defaults to LOAD_DIR; override with PATCHEVAL_PPO_CRITIC_LOAD_DIR)." >&2
    exit 1
  fi
  if [[ "$(realpath -m "${PPO_CRITIC_SAVE_DIR}")" == "$(realpath -m "${SAVE_DIR}")" ]]; then
    echo "PatchEval PPO requires separate actor and critic save paths." >&2
    exit 1
  fi
  if is_true "${PPO_USE_MEGATRON_ROLE_CONFIG:-false}"; then
    echo "PatchEval PPO preflight uses legacy critic arguments; role config is not supported by this environment." >&2
    exit 1
  fi
  if is_true "${DAPO_filter:-false}"; then
    echo "PatchEval PPO requires PATCHEVAL_DAPO_FILTER=false." >&2
    exit 1
  fi
  for ppo_size in "${ACTOR_NUM_NODES}" "${ACTOR_NUM_GPUS_PER_NODE}" "${CRITIC_NUM_NODES}" "${CRITIC_NUM_GPUS_PER_NODE}" "${TP_SIZE}" "${PP_SIZE}" "${CP_SIZE}"; do
    if [[ ! "${ppo_size}" =~ ^[1-9][0-9]*$ ]]; then
      echo "PatchEval PPO GPU and model parallel sizes must be positive integers." >&2
      exit 1
    fi
  done
  ppo_parallel_size=$((TP_SIZE * PP_SIZE * CP_SIZE))
  if (( (ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE) % ppo_parallel_size != 0 || (CRITIC_NUM_NODES * CRITIC_NUM_GPUS_PER_NODE) % ppo_parallel_size != 0 )); then
    echo "PatchEval PPO actor and critic GPU counts must each be divisible by TP*PP*CP (${ppo_parallel_size})." >&2
    exit 1
  fi
fi

require_dir "${AIEVOBOX_ROOT}" "AIEVOBOX_ROOT"
require_dir "${SLIME_HOME}" "SLIME_HOME"
require_dir "${MEGATRON_HOME}" "MEGATRON_HOME"
require_file "${MODEL_SCRIPT}" "Slime model script"
require_file "${TRAIN_ENTRYPOINT}" "Slime train entrypoint"
require_dir "${HF_CKPT_DIR}" "HF_CKPT_DIR"
if [[ -n "${AIEVOBOX_AGENT_CONFIG:-}" ]]; then
  require_file "${AIEVOBOX_AGENT_CONFIG}" "AIEVOBOX_AGENT_CONFIG"
fi
if [[ -n "${AIEVOBOX_AGENT_START_CONFIG:-}" ]]; then
  require_file "${AIEVOBOX_AGENT_START_CONFIG}" "AIEVOBOX_AGENT_START_CONFIG"
fi
if [[ -n "${MEGATRON_CONFIG_PATH:-}" ]]; then
  require_file "${MEGATRON_CONFIG_PATH}" "MEGATRON_CONFIG_PATH"
fi
mkdir -p "${SAVE_DIR}" "${WANDB_DIR}" "${LOG_ROOT}"

if [[ -z "${RL_ROLLOUT_GROUP_BATCH_SIZE:-}" && -n "${RL_GLOBAL_BATCH_SIZE:-}" && -n "${RL_GROUP_SIZE:-}" ]]; then
  export RL_ROLLOUT_GROUP_BATCH_SIZE="$((RL_GLOBAL_BATCH_SIZE / RL_GROUP_SIZE))"
fi
if [[ -z "${RL_GLOBAL_BATCH_SIZE:-}" && -n "${RL_ROLLOUT_GROUP_BATCH_SIZE:-}" && -n "${RL_GROUP_SIZE:-}" ]]; then
  export RL_GLOBAL_BATCH_SIZE="$((RL_ROLLOUT_GROUP_BATCH_SIZE * RL_GROUP_SIZE))"
fi

if (( RL_GROUP_SIZE <= 0 || RL_ROLLOUT_GROUP_BATCH_SIZE <= 0 || RL_GLOBAL_BATCH_SIZE <= 0 )); then
  echo "RL_GROUP_SIZE, RL_ROLLOUT_GROUP_BATCH_SIZE, and RL_GLOBAL_BATCH_SIZE must be positive" >&2
  exit 1
fi

if [[ -z "${AIEVOBOX_RUN_DIR:-}" ]]; then
  # Reuse the buffer_server's run dir if it already created one (written to
  # .current_run by run_buffer_server.sh). This keeps all logs (buffer_server,
  # gateway, slime, timing) in the same directory.
  if [[ -f "${LOG_ROOT}/.current_run" ]]; then
    export AIEVOBOX_RUN_DIR="$(cat "${LOG_ROOT}/.current_run")"
  else
    export AIEVOBOX_RUN_DIR="${LOG_ROOT}/$(date +%Y%m%d-%H%M%S)"
  fi
fi
mkdir -p "${AIEVOBOX_RUN_DIR}"
printf '%s\n' "${AIEVOBOX_RUN_DIR}" > "${LOG_ROOT}/.current_run"
export SAFACTORY_TIMING_LOG="${AIEVOBOX_RUN_DIR}/timing.jsonl"

ROLLOUT_BUFFER_URL="http://${BUFFER_SERVER_HOST}:${BUFFER_SERVER_PORT}"
LLM_PROXY_URL="http://${LLM_PROXY_HOST}:${LLM_PROXY_PORT}"
export ROLLOUT_BUFFER_URL LLM_PROXY_URL

export WANDB_MODE
export PYTHONUNBUFFERED
export PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF
export MODEL_ARGS_ROTARY_BASE

source "${MODEL_SCRIPT}"
if ! declare -p MODEL_ARGS >/dev/null 2>&1; then
  MODEL_ARGS=()
fi
if [[ -n "${MODEL_ARGS_EXTRA:-}" ]]; then
  read -r -a MODEL_ARGS_EXTRA_ARRAY <<< "${MODEL_ARGS_EXTRA}"
  MODEL_ARGS+=("${MODEL_ARGS_EXTRA_ARRAY[@]}")
fi

CKPT_ARGS=(
  --hf-checkpoint "${HF_CKPT_DIR}"
  --save "${SAVE_DIR}"
  --save-interval "${SAVE_INTERVAL}"
)
if [[ -n "${LOAD_DIR:-}" ]]; then
  require_dir "${LOAD_DIR}" "LOAD_DIR"
  CKPT_ARGS+=(--load "${LOAD_DIR}")
fi
if [[ -n "${REF_LOAD_DIR:-}" ]]; then
  require_dir "${REF_LOAD_DIR}" "REF_LOAD_DIR"
  CKPT_ARGS+=(--ref-load "${REF_LOAD_DIR}")
fi

if [[ -n "${SGLANG_LOGGING_CONFIG_PATH:-}" ]]; then
  require_file "${SGLANG_LOGGING_CONFIG_PATH}" "SGLang logging config"
  export SGLANG_LOGGING_CONFIG_PATH
else
  unset SGLANG_LOGGING_CONFIG_PATH
fi

ROLLOUT_ARGS=(
  --rollout-function-path "${ROLLOUT_FUNCTION_PATH}"
  --rollout-buffer-url "${ROLLOUT_BUFFER_URL}"
  --disable-rollout-global-dataset
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${RL_ROLLOUT_GROUP_BATCH_SIZE}"
  --n-samples-per-prompt "${RL_GROUP_SIZE}"
  --rollout-num-process "${ROLLOUT_NUM_PROCESS:-${RL_GLOBAL_BATCH_SIZE}}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN:-32768}"
  --rollout-temperature "${LLM_TEMPERATURE}"
  --global-batch-size "${RL_GLOBAL_BATCH_SIZE}"
  --loss-mask-type "${LOSS_MASK_TYPE}"
)
if [[ -n "${ROLLOUT_TASK_TYPE:-}" ]]; then
  ROLLOUT_ARGS+=(--rollout-task-type "${ROLLOUT_TASK_TYPE}")
fi
if [[ -n "${SLIME_ROLLOUT_TOP_P:-}" ]]; then
  ROLLOUT_ARGS+=(--rollout-top-p "${SLIME_ROLLOUT_TOP_P}")
fi
if [[ -n "${NUM_STEPS_PER_ROLLOUT:-}" ]]; then
  ROLLOUT_ARGS+=(--num-steps-per-rollout "${NUM_STEPS_PER_ROLLOUT}")
fi
if [[ -n "${CUSTOM_REWARD_POST_PROCESS_PATH:-}" ]]; then
  ROLLOUT_ARGS+=(--custom-reward-post-process-path "${CUSTOM_REWARD_POST_PROCESS_PATH}")
fi

# Native Slime eval is blocking by design.  The SAfactory rollout function
# switches to its isolated validation producer when evaluation=True.
EVAL_ARGS=()
if [[ -n "${SAFACTORY_EVAL_INTERVAL:-}" ]]; then
  : "${PPO_VALIDATION_CONFIG:?SAFACTORY_EVAL_INTERVAL requires PPO_VALIDATION_CONFIG}"
  if [[ "${SAFACTORY_EVAL_KIND:-swe_smith}" == "patcheval" || "${SAFACTORY_EVAL_KIND:-swe_smith}" == "patch_eval" ]]; then
    eval_dataset="${SAFACTORY_EVAL_DATASET:-${AIEVOBOX_AGENT_CONFIG}}"
    eval_name="patcheval_validation"
  else
    eval_dataset="${SAFACTORY_EVAL_DATASET:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/dataset/SWE-bench/SWE-smith/splits/internal-images-seed-20261125/swe_smith.validation.parquet}"
    eval_name="swe_smith_validation"
    if [[ "${SAFACTORY_EVAL_KIND:-}" == "swebench_verified" ]]; then
      eval_name="swebench_verified_validation"
    fi
  fi
  require_file "${eval_dataset}" "SAFACTORY_EVAL_DATASET"
  if [[ -n "${SAFACTORY_EVAL_EXCLUDE_DATASET:-}" ]]; then
    require_file "${SAFACTORY_EVAL_EXCLUDE_DATASET}" "SAFACTORY_EVAL_EXCLUDE_DATASET"
  fi
  EVAL_ARGS+=(
    --eval-interval "${SAFACTORY_EVAL_INTERVAL}"
    --eval-prompt-data "${eval_name}" "${eval_dataset}"
    --n-samples-per-eval-prompt 1
    --eval-function-path "rl.slime_generator.generate_rollout"
  )
  if is_true "${SAFACTORY_SKIP_EVAL_BEFORE_TRAIN:-true}"; then
    EVAL_ARGS+=(--skip-eval-before-train)
  fi
fi

MEGATRON_ARGS=(
  --train-backend "${TRAIN_BACKEND}"
  --megatron-to-hf-mode "${MEGATRON_TO_HF_MODE}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
  --sequence-parallel
  --expert-model-parallel-size "${EP_SIZE}"
  --expert-tensor-parallel-size "${ETP_SIZE}"
  --recompute-granularity "${RECOMPUTE_GRANULARITY}"
  --recompute-method "${RECOMPUTE_METHOD}"
  --recompute-num-layers "${RECOMPUTE_NUM_LAYERS}"
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend "${ATTENTION_BACKEND}"
  --distributed-timeout-minutes "${DISTRIBUTED_TIMEOUT_MINUTES:-10}"
)
if [[ -n "${MEGATRON_CONFIG_PATH:-}" ]]; then
  MEGATRON_ARGS+=(--megatron-config-path "${MEGATRON_CONFIG_PATH}")
fi
# CP communication type: Megatron defaults to "p2p", but the HuggingfaceAttention
# backend (transformer_impl="local", used with --attention-backend flash) only
# implements all-gather CP (_AllGatherForDuplicatedComputation in hf_attention.py).
# With p2p the TransformerConfig __post_init__ raises:
#   "fallback_to_eager_attn only supports all_gather communication type for
#    context parallelism, but got self.cp_comm_type='p2p' instead."
# Only take effect when CP_SIZE > 1.
if (( CP_SIZE > 1 )); then
  MEGATRON_ARGS+=(--cp-comm-type all_gather)
fi
if [[ -n "${DECODER_LAST_PIPELINE_NUM_LAYERS:-}" ]]; then
  MEGATRON_ARGS+=(--decoder-last-pipeline-num-layers "${DECODER_LAST_PIPELINE_NUM_LAYERS}")
fi
# CPU offload optimizer: moves fp32 master weights + Adam states (~81GB at TP=4)
# to CPU, leaving only bf16 weights + bf16 grad (~27GB) on GPU. Critical for
# 27B model on 140GB GPUs where weights+optimizer would otherwise OOM.
# Toggle via OPTIMIZER_CPU_OFFLOAD (default: true for 27B on 8-card TP=4).
if is_true "${OPTIMIZER_CPU_OFFLOAD:-true}"; then
  MEGATRON_ARGS+=(--optimizer-cpu-offload --use-precision-aware-optimizer)
fi

TRAIN_ARGS=(
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
)
if is_true "${USE_DYNAMIC_BATCH_SIZE}"; then
  TRAIN_ARGS+=(--use-dynamic-batch-size)
fi
if is_true "${USE_DYNAMIC_GLOBAL_BATCH_SIZE}"; then
  TRAIN_ARGS+=(--use-dynamic-global-batch-size)
fi
if is_true "${CALCULATE_PER_TOKEN_LOSS}"; then
  TRAIN_ARGS+=(--calculate-per-token-loss)
fi
if is_true "${NO_CHECK_NAN_IN_LOSS_AND_GRAD:-true}"; then
  TRAIN_ARGS+=(--no-check-for-nan-in-loss-and-grad)
fi
# Long-trajectory OOM: chunk vocab-parallel entropy/logprob so the fp32
# [T, vocab/TP] transient stays small. Recompute drops those tensors in backward.
if [[ -n "${LOG_PROBS_CHUNK_SIZE:-}" && "${LOG_PROBS_CHUNK_SIZE}" != "-1" ]]; then
  TRAIN_ARGS+=(--log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE}")
fi
if is_true "${RECOMPUTE_LOSS_FUNCTION:-false}"; then
  TRAIN_ARGS+=(--recompute-loss-function)
fi

GRPO_ARGS=(
  --advantage-estimator "${ADVANTAGE_ESTIMATOR}"
  --entropy-coef "${ENTROPY_COEF}"
  --eps-clip "${EPS_CLIP}"
  --kl-loss-coef "${KL_LOSS_COEF:-0.00}"
  --kl-loss-type "${KL_LOSS_TYPE:-low_var_kl}"
  --kl-coef "${KL_COEF:-0.00}"
)
TRAIN_RESOURCE_ARGS=(
  --actor-num-nodes "${ACTOR_NUM_NODES}"
  --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE}"
)
if [[ "${ADVANTAGE_ESTIMATOR}" == "ppo" ]]; then
  : "${CRITIC_NUM_NODES:=${ACTOR_NUM_NODES}}"
  : "${CRITIC_NUM_GPUS_PER_NODE:=${ACTOR_NUM_GPUS_PER_NODE}}"
  TRAIN_RESOURCE_ARGS+=(
    --critic-num-nodes "${CRITIC_NUM_NODES}"
    --critic-num-gpus-per-node "${CRITIC_NUM_GPUS_PER_NODE}"
  )
  GRPO_ARGS+=(
    --gamma "${PPO_GAMMA:-1.0}"
    --lambd "${PPO_LAMBD:-1.0}"
    --value-clip "${PPO_VALUE_CLIP:-0.2}"
    --num-critic-only-steps "${PPO_NUM_CRITIC_ONLY_STEPS:-0}"
  )
  if is_true "${PPO_USE_MEGATRON_ROLE_CONFIG:-false}"; then
    : "${MEGATRON_CONFIG_PATH:?PPO Megatron role config path is required}"
    require_file "${MEGATRON_CONFIG_PATH}" "PPO Megatron role config"
  else
    if [[ -n "${PPO_CRITIC_LOAD_DIR:-}" ]]; then
      require_dir "${PPO_CRITIC_LOAD_DIR}" "PPO_CRITIC_LOAD_DIR"
      GRPO_ARGS+=(--critic-load "${PPO_CRITIC_LOAD_DIR}")
    fi
    if [[ -n "${PPO_CRITIC_SAVE_DIR:-}" ]]; then
      mkdir -p "${PPO_CRITIC_SAVE_DIR}"
      GRPO_ARGS+=(--critic-save "${PPO_CRITIC_SAVE_DIR}")
    fi
    if [[ -n "${PPO_CRITIC_LR:-}" ]]; then
      GRPO_ARGS+=(--critic-lr "${PPO_CRITIC_LR}")
    fi
    if [[ -n "${PPO_CRITIC_LR_WARMUP_ITERS:-}" ]]; then
      GRPO_ARGS+=(--critic-lr-warmup-iters "${PPO_CRITIC_LR_WARMUP_ITERS}")
    fi
  fi
  if is_true "${PPO_NORMALIZE_ADVANTAGES:-true}"; then
    GRPO_ARGS+=(--normalize-advantages)
  fi
fi
if is_true "${USE_KL_LOSS:-false}"; then
  GRPO_ARGS+=(--use-kl-loss)
fi
if [[ -n "${EPS_CLIP_HIGH:-}" ]]; then
  GRPO_ARGS+=(--eps-clip-high "${EPS_CLIP_HIGH}")
fi
if ! is_true "${GRPO_STD_NORMALIZATION:-true}"; then
  GRPO_ARGS+=(--disable-grpo-std-normalization)
fi
if is_true "${USE_OPD:-false}"; then
  GRPO_ARGS+=(--use-opd --opd-type "${OPD_TYPE:-sglang}" --opd-kl-coef "${OPD_KL_COEF:-1.0}")
fi

TEACHER_ARGS=()
if [[ -n "${TEACHER_URL:-}" ]]; then
  TEACHER_ARGS=(--rm-url "${TEACHER_URL}")
fi

OPTIMIZER_ARGS=(
  --optimizer "${OPTIMIZER}"
  --lr "${LR}"
  --lr-decay-style "${LR_DECAY_STYLE}"
  --weight-decay "${WEIGHT_DECAY}"
  --adam-beta1 "${ADAM_BETA1}"
  --adam-beta2 "${ADAM_BETA2}"
)

WANDB_ARGS=()
if is_true "${USE_WANDB}"; then
  WANDB_ARGS=(
    --use-wandb
    --wandb-project "${WANDB_PROJECT}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-dir "${WANDB_DIR}"
  )
  if [[ -n "${WANDB_TEAM}" ]]; then
    WANDB_ARGS+=(--wandb-team "${WANDB_TEAM}")
  fi
  if is_true "${WANDB_ALWAYS_USE_TRAIN_STEP}"; then
    WANDB_ARGS+=(--wandb-always-use-train-step)
  fi
  if ! is_true "${WANDB_RANDOM_SUFFIX:-true}"; then
    WANDB_ARGS+=(--disable-wandb-random-suffix)
  fi
fi

read -r -a CUDA_GRAPH_BS_ARRAY <<< "${SGLANG_CUDA_GRAPH_BS:-}"
SGLANG_ARGS=(
  --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
  --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION_STATIC}"
  --sglang-attention-backend "${SGLANG_ATTENTION_BACKEND}"
  --sglang-log-level "${SGLANG_LOG_LEVEL}"
  --sglang-log-level-http "${SGLANG_LOG_LEVEL_HTTP}"
)
if [[ -n "${SGLANG_TOOL_CALL_PARSER:-}" ]]; then
  SGLANG_ARGS+=(--sglang-tool-call-parser "${SGLANG_TOOL_CALL_PARSER}")
fi
if [[ -n "${SGLANG_REASONING_PARSER:-}" ]]; then
  SGLANG_ARGS+=(--sglang-reasoning-parser "${SGLANG_REASONING_PARSER}")
fi
if [[ -n "${SGLANG_MAX_RUNNING_REQUESTS:-}" ]]; then
  SGLANG_ARGS+=(--sglang-max-running-requests "${SGLANG_MAX_RUNNING_REQUESTS}")
fi
if [[ -n "${SGLANG_SCHEDULE_CONSERVATIVENESS:-}" ]]; then
  SGLANG_ARGS+=(--sglang-schedule-conservativeness "${SGLANG_SCHEDULE_CONSERVATIVENESS}")
fi
if [[ -n "${SGLANG_CHUNKED_PREFILL_SIZE:-}" ]]; then
  SGLANG_ARGS+=(--sglang-chunked-prefill-size "${SGLANG_CHUNKED_PREFILL_SIZE}")
fi
if ((${#CUDA_GRAPH_BS_ARRAY[@]} > 0)); then
  SGLANG_ARGS+=(--sglang-cuda-graph-bs "${CUDA_GRAPH_BS_ARRAY[@]}")
fi
if is_true "${SGLANG_ENABLE_MIXED_CHUNK:-false}"; then
  SGLANG_ARGS+=(--sglang-enable-mixed-chunk)
fi
# Prefix (RadixAttention) caching: reuse KV cache for shared prompt prefixes
# (system prompt, task template, conversation history across multi-turn agent
# steps). Big win for PatchEval where every episode shares the same system
# prompt and the same task description across GRPO samples. Without this the
# SGLang log shows #cached-token: 0 on every prefill. Default on; disable via
# SGLANG_ENABLE_PREFIX_CACHING=false.
if is_true "${SGLANG_ENABLE_PREFIX_CACHING:-true}"; then
  SGLANG_ARGS+=(--sglang-enable-prefix-caching)
fi

# Mamba/GDN scheduler strategy: official Qwen3.5-27B uses extra_buffer to
# avoid illegal memory access in mamba_pool allocation.
SGLANG_ARGS+=(--sglang-mamba-scheduler-strategy "${SGLANG_MAMBA_SCHEDULER_STRATEGY:-extra_buffer}")

# EAGLE speculative decoding: official Qwen3.5-27B uses EAGLE for faster decode.
if [[ -n "${SGLANG_SPECULATIVE_ALGORITHM:-}" ]]; then
  SGLANG_ARGS+=(
    --sglang-speculative-algorithm "${SGLANG_SPECULATIVE_ALGORITHM}"
    --sglang-speculative-num-steps "${SGLANG_SPECULATIVE_NUM_STEPS:-3}"
    --sglang-speculative-eagle-topk "${SGLANG_SPECULATIVE_EAGLE_TOPK:-1}"
    --sglang-speculative-num-draft-tokens "${SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS:-4}"
  )
fi

# Router policy: how the SGLang router distributes requests across engines.
#   cache_aware (sglang default) — greedy per-request prefix match; under high
#                     concurrency it scatters one session's turns across
#                     engines, so ~78% of prefills recompute the full prompt
#                     (cached-token=0). Wastes the multi-engine capacity.
#   manual (chosen here) — sticky-session routing via the X-SMG-Routing-Key
#                     header that llm_proxy now sends. Each session_id is pinned
#                     to one worker and stays there (only remaps if that worker
#                     dies). Stronger stickiness than consistent_hashing, ideal
#                     for fixed-engine RL rollouts. Supported since SGLang Model
#                     Gateway v0.3.1 (PR #15907, 2025-12-27); the installed
#                     sglang_router 0.3.2 has it. `consistent_hashing` is a
#                     newer CLI choice (PR #17972, 2026-02-15) NOT in 0.3.2, so do
#                     NOT set SGLANG_ROUTER_POLICY=consistent_hashing on this
#                     build (argparse will reject it and crash startup).
#                     Override via SGLANG_ROUTER_POLICY if needed.
SGLANG_ARGS+=(--router-policy "${SGLANG_ROUTER_POLICY:-manual}")

# Colocate mode: training (Megatron) and inference (SGLang) share the SAME GPUs.
# Required for big models on few GPUs (e.g. 27B on a single 8-card node): the
# dedicated-pool split (actor + rollout = NUM_GPUS) would need ~16 cards for 27B,
# but colocate time-shares 8 cards via CPU offload between rollout/train phases.
# When on, --rollout-num-gpus is ignored (auto = actor GPUs) and --offload is
# forced by the trainer. Set SLIME_COLOCATE=1 to enable.
COLOCATE_ARGS=()
ROLLOUT_NUM_GPUS_ARG=""
if is_true "${SLIME_COLOCATE:-false}"; then
  COLOCATE_ARGS=(--colocate)
  # In colocate mode, --rollout-num-gpus is auto-set to actor GPUs.
  # Don't pass it (matches official Qwen3.5-27B script).
  echo "  Colocate: ON (train+rollout share all actor GPUs)"
else
  ROLLOUT_NUM_GPUS_ARG="--rollout-num-gpus ${ROLLOUT_NUM_GPUS}"
fi

RAY_RUNTIME_PYTHONPATH="${SLIME_HOME}:${AIEVOBOX_ROOT}/rl:${AIEVOBOX_ROOT}:${MEGATRON_HOME}"
if [[ -n "${PYTHONPATH:-}" ]]; then
  RAY_RUNTIME_PYTHONPATH="${RAY_RUNTIME_PYTHONPATH}:${PYTHONPATH}"
fi

# Colocate mode requires torch_memory_saver for both training and rollout engines.
# The training actor sets LD_PRELOAD in actor_group.py, but the sglang rollout
# engine does NOT — without it, torch_memory_saver fails to initialize
# (_TorchMemorySaverImpl crashes). Compute the .so path and inject it into the
# Ray runtime env so sglang engines also get the hook.
TMS_HOOK_SO=""
if is_true "${SLIME_COLOCATE:-false}"; then
  TMS_HOOK_SO=$(python3 -c "
import torch_memory_saver, os
p = os.path.join(os.path.dirname(os.path.dirname(torch_memory_saver.__file__)),
                 'torch_memory_saver_hook_mode_preload.abi3.so')
print(p if os.path.exists(p) else '')
" 2>/dev/null || echo "")
  if [[ -z "${TMS_HOOK_SO}" ]]; then
    echo "WARNING: torch_memory_saver_hook_mode_preload.abi3.so not found; colocate may fail"
  fi
fi

RUNTIME_ENV_JSON="{\
  \"env_vars\": {\
    \"AIEVOBOX_ROOT\": \"${AIEVOBOX_ROOT}\",\
    \"AIEVOBOX_RUN_DIR\": \"${AIEVOBOX_RUN_DIR}\",\
    \"LOG_ROOT\": \"${LOG_ROOT}\",\
    \"SAFACTORY_TIMING_LOG\": \"${SAFACTORY_TIMING_LOG}\",\
    \"PYTHONPATH\": \"${RAY_RUNTIME_PYTHONPATH}\",\
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"${CUDA_DEVICE_MAX_CONNECTIONS}\",\
    \"OMP_NUM_THREADS\": \"${OMP_NUM_THREADS:-1}\",\
    \"MKL_NUM_THREADS\": \"${MKL_NUM_THREADS:-1}\",\
    \"OPENBLAS_NUM_THREADS\": \"${OPENBLAS_NUM_THREADS:-1}\",\
    \"LLM_PROXY_PORT\": \"${LLM_PROXY_PORT}\",\
    \"LLM_MAX_LENGTH\": \"${LLM_MAX_LENGTH}\",\
    \"LLM_TEMPERATURE\": \"${LLM_TEMPERATURE}\",\
    \"LLM_TOP_P\": \"${LLM_TOP_P}\",\
    \"AIEVOBOX_LLM_PROXY_WORKERS\": \"${AIEVOBOX_LLM_PROXY_WORKERS}\",\
    \"AIEVOBOX_TRAININFO_WORKERS\": \"${AIEVOBOX_TRAININFO_WORKERS}\",\
    \"AIEVOBOX_POOL_SIZE\": \"${AIEVOBOX_POOL_SIZE:-0}\",\
    \"AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED\": \"${AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED:-true}\",\
    \"AIEVOBOX_ROLLOUT_POLL_TIMEOUT_S\": \"${AIEVOBOX_ROLLOUT_POLL_TIMEOUT_S:-30}\",\
    \"AIEVOBOX_ROLLOUT_FETCH_INTERVAL_S\": \"${AIEVOBOX_ROLLOUT_FETCH_INTERVAL_S:-5}\",\
    \"AIEVOBOX_START_ROLLOUT_TIMEOUT_S\": \"${AIEVOBOX_START_ROLLOUT_TIMEOUT_S:-120}\",\
    \"AIEVOBOX_ROLLOUT_CONTROL_TIMEOUT_S\": \"${AIEVOBOX_ROLLOUT_CONTROL_TIMEOUT_S:-120}\",\
    \"LLM_PROXY_URL\": \"${LLM_PROXY_URL}\",\
    \"ROLLOUT_BUFFER_URL\": \"${ROLLOUT_BUFFER_URL}\",\
    \"SLIME_ROLLBUF_RESTART_TRAINING\": \"${SLIME_ROLLBUF_RESTART_TRAINING}\",\
    \"RL_OFF_BY_N\": \"${RL_OFF_BY_N}\",\
    \"ROLLOUT_NUM_PROCESS\": \"${ROLLOUT_NUM_PROCESS:-${RL_GLOBAL_BATCH_SIZE}}\",\
    \"DAPO_filter\": \"${DAPO_filter}\",\
    \"LLM_PROXY_ENABLE_CONSOLE_LOG\": \"${LLM_PROXY_ENABLE_CONSOLE_LOG}\",\
    \"AIEVOBOX_DEBUG_CACHE_PROCESSOR_COMPARE\": \"${AIEVOBOX_DEBUG_CACHE_PROCESSOR_COMPARE:-0}\",\
    \"TEACHER_URL\": \"${TEACHER_URL:-}\",\
    \"RM_URL\": \"${TEACHER_URL:-}\",\
    \"OPD_TEACHER_MAX_CONCURRENCY\": \"${OPD_TEACHER_MAX_CONCURRENCY:-}\",\
    \"OPD_TEACHER_TIMEOUT_SECONDS\": \"${OPD_TEACHER_TIMEOUT_SECONDS:-}\",\
    \"WANDB_MODE\": \"${WANDB_MODE}\",\
    \"WANDB_DIR\": \"${WANDB_DIR}\",\
    \"NCCL_IB_DISABLE\": \"${NCCL_IB_DISABLE:-1}\",\
    \"NCCL_NET\": \"${NCCL_NET:-Socket}\",\
    \"NCCL_SOCKET_IFNAME\": \"${NCCL_SOCKET_IFNAME:-^lo,docker0,kube-ipvs0,host0}\",\
    \"PYTORCH_CUDA_ALLOC_CONF\": \"${PYTORCH_CUDA_ALLOC_CONF}\",\
    \"PYTORCH_ALLOC_CONF\": \"${PYTORCH_ALLOC_CONF}\",\
    \"LOSS_MASK_TYPE\": \"${LOSS_MASK_TYPE:-qwen3_5}\",\
    \"SAFACTORY_RL_PATCHES\": \"${SAFACTORY_RL_PATCHES:-}\",\
    \"PPO_PHYSICAL_TRAIN_GPUS\": \"${PPO_PHYSICAL_TRAIN_GPUS:-}\",\
    \"PPO_PHYSICAL_ROLLOUT_GPUS\": \"${PPO_PHYSICAL_ROLLOUT_GPUS:-}\",\
    \"PPO_GPU_NODE_COUNT\": \"${PPO_GPU_NODE_COUNT:-}\",\
    \"PPO_GPUS_PER_NODE\": \"${PPO_GPUS_PER_NODE:-}\",\
    \"PPO_PLACEMENT_ROLES\": \"${PPO_PLACEMENT_ROLES:-}\",\
    \"PPO_TOPOLOGY_REQUIRE_CLUSTER_COVERAGE\": \"${PPO_TOPOLOGY_REQUIRE_CLUSTER_COVERAGE:-true}\",\
    \"PPO_ROLLOUT_MANAGER_NODE_IP\": \"${PPO_ROLLOUT_MANAGER_NODE_IP:-}\",\
    \"SAFACTORY_DUAL_POLICY_PPO\": \"${SAFACTORY_DUAL_POLICY_PPO:-false}\",\
    \"SAFACTORY_POLICY_ID\": \"${SAFACTORY_POLICY_ID:-}\",\
    \"SAFACTORY_POLICY_MODEL\": \"${SAFACTORY_POLICY_MODEL:-}\",\
    \"SAFACTORY_DUAL_POLICY_PEER_ID\": \"${SAFACTORY_DUAL_POLICY_PEER_ID:-}\",\
    \"SAFACTORY_DUAL_POLICY_COORD_ROOT\": \"${SAFACTORY_DUAL_POLICY_COORD_ROOT:-}\",\
    \"AIEVOBOX_JOB_SESSION\": \"${AIEVOBOX_JOB_SESSION:-}\",\
    \"RL_MODEL\": \"${RL_MODEL:-}\",\
    \"ACTOR_NUM_NODES\": \"${ACTOR_NUM_NODES:-}\",\
    \"ACTOR_NUM_GPUS_PER_NODE\": \"${ACTOR_NUM_GPUS_PER_NODE:-}\",\
    \"CRITIC_NUM_NODES\": \"${CRITIC_NUM_NODES:-}\",\
    \"CRITIC_NUM_GPUS_PER_NODE\": \"${CRITIC_NUM_GPUS_PER_NODE:-}\",\
    \"FUSED_VOCAB_LOGPROB\": \"${FUSED_VOCAB_LOGPROB:-0}\",\
    \"FUSED_VOCAB_CHUNK\": \"${FUSED_VOCAB_CHUNK:-4096}\",\
    \"AIEVOBOX_EVAL_POOL_SIZE\": \"${AIEVOBOX_EVAL_POOL_SIZE:-}\",\
    \"AIEVOBOX_EVAL_MAX_STEPS\": \"${AIEVOBOX_EVAL_MAX_STEPS:-1}\",\
    \"AIEVOBOX_EVAL_DB_ROOT\": \"${AIEVOBOX_EVAL_DB_ROOT:-}\",\
    \"AIEVOBOX_EVAL_AGENT_CONFIG\": \"${AIEVOBOX_EVAL_AGENT_CONFIG:-}\",\
    \"AIEVOBOX_EVAL_AGENT_START_CONFIG\": \"${AIEVOBOX_EVAL_AGENT_START_CONFIG:-}\",\
    \"PPO_VALIDATION_CONFIG\": \"${PPO_VALIDATION_CONFIG:-}\",\
    \"CODING_PPO_VALIDATION_CONFIG\": \"${CODING_PPO_VALIDATION_CONFIG:-}\",\
    \"SAFACTORY_EVAL_DATASET\": \"${SAFACTORY_EVAL_DATASET:-}\",\
    \"SAFACTORY_EVAL_EXCLUDE_DATASET\": \"${SAFACTORY_EVAL_EXCLUDE_DATASET:-}\",\
    \"SAFACTORY_EVAL_KIND\": \"${SAFACTORY_EVAL_KIND:-swe_smith}\",\
    \"SAFACTORY_EVAL_NUM_TASKS\": \"${SAFACTORY_EVAL_NUM_TASKS:-222}\",\
    \"SAFACTORY_EVAL_TIMEOUT_S\": \"${SAFACTORY_EVAL_TIMEOUT_S:-4200}\"\
  }\
}"

echo "Starting ${AIEVOBOX_EXAMPLE_NAME:-rl} Slime generator"
echo "  Python: ${PYTHON_BIN}"
echo "  Ray: ${RAY_BIN}"
echo "  Train entrypoint: ${TRAIN_ENTRYPOINT}"
echo "  Mode: ${AIEVOBOX_MODE}"
echo "  Run dir: ${AIEVOBOX_RUN_DIR}"
echo "  Slime: ${SLIME_HOME}"
echo "  Megatron: ${MEGATRON_HOME}"
echo "  HF checkpoint: ${HF_CKPT_DIR}"
echo "  Load dir: ${LOAD_DIR:-<none>}"
echo "  Advantage estimator: ${ADVANTAGE_ESTIMATOR}"
if [[ "${ADVANTAGE_ESTIMATOR}" == "ppo" ]]; then
  echo "  PPO critic load: ${PPO_CRITIC_LOAD_DIR:-${LOAD_DIR:-<none>}}"
  echo "  PPO critic save: ${PPO_CRITIC_SAVE_DIR:-<none>}"
  echo "  PPO gamma/lambda: ${PPO_GAMMA:-1.0}/${PPO_LAMBD:-1.0}"
fi
echo "  Actor GPUs/node: ${ACTOR_NUM_GPUS_PER_NODE}"
if [[ "${ADVANTAGE_ESTIMATOR}" == "ppo" ]]; then
  echo "  Critic nodes: ${CRITIC_NUM_NODES}"
  echo "  Critic GPUs/node: ${CRITIC_NUM_GPUS_PER_NODE}"
fi
echo "  Rollout GPUs: ${ROLLOUT_NUM_GPUS}"
echo "  Rollout GPUs/engine: ${ROLLOUT_NUM_GPUS_PER_ENGINE}"
echo "  Rollout buffer: ${ROLLOUT_BUFFER_URL}"
echo "  LLM proxy: ${LLM_PROXY_URL}"

cd "${AIEVOBOX_ROOT}"

RAY_START_ARGS=(start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${NUM_GPUS}" --disable-usage-stats)
if [[ -n "${RAY_PORT:-}" ]]; then
  RAY_START_ARGS+=(--port "${RAY_PORT}")
fi
# Multi-node: pre-build the Ray cluster manually (head + `ray start --address`
# on workers), then run with SKIP_RAY_START=1 so this script reuses the existing
# cluster instead of `ray start --head` (which would restart Ray and drop the
# workers).
if is_true "${SKIP_RAY_START:-false}"; then
  echo "SKIP_RAY_START=1: reusing existing Ray cluster at ${RAY_ADDRESS} (multi-node)"
else
  "${RAY_BIN}" "${RAY_START_ARGS[@]}"
fi

"${RAY_BIN}" job submit --address="${RAY_ADDRESS}" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- "${PYTHON_BIN}" "${TRAIN_ENTRYPOINT}" \
  "${TRAIN_RESOURCE_ARGS[@]}" \
  ${ROLLOUT_NUM_GPUS_ARG} \
  "${MODEL_ARGS[@]}" \
  "${MEGATRON_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${GRPO_ARGS[@]}" \
  "${WANDB_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${COLOCATE_ARGS[@]}" \
  "${TEACHER_ARGS[@]}" \
  "${EVAL_ARGS[@]}" \
  2>&1 | tee "${AIEVOBOX_RUN_DIR}/slime.log"
