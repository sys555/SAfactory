#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="${CODING_AGENT_SCRIPT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
SLIME_DIR="${SLIME_DIR:-/root/slime}"

: "${HF_CHECKPOINT:?HF_CHECKPOINT is required}"
: "${REF_MODEL_PATH:?REF_MODEL_PATH is required}"
: "${PROMPT_DATA:?PROMPT_DATA is required}"
: "${SAVE_DIR:?SAVE_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${MASTER_ADDR:?MASTER_ADDR is required}"
: "${SLIME_AGENT_NODE_TARBALL:?SLIME_AGENT_NODE_TARBALL is required}"
: "${SLIME_AGENT_CODEX_TARBALL:?SLIME_AGENT_CODEX_TARBALL is required}"

export SWE_AGENT=codex
export SWE_TRAIN_PROTOCOL="${SWE_TRAIN_PROTOCOL:-scaleswe}"
export SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY="${SLIME_AGENT_SANDBOX_IMAGE_METADATA_KEY:-image}"
export ADAPTER_BIND_HOST="${ADAPTER_BIND_HOST:-0.0.0.0}"
export ADAPTER_PORT="${ADAPTER_PORT:-18001}"
export SWE_AGENT_TIME_BUDGET_SEC="${SWE_AGENT_TIME_BUDGET_SEC:-3600}"
export SWE_EVAL_TIMEOUT_SEC="${SWE_EVAL_TIMEOUT_SEC:-600}"
export SWE_BOOT_CONCURRENCY="${SWE_BOOT_CONCURRENCY:-8}"

TP_SIZE="${TP_SIZE:-4}"
PP_SIZE="${PP_SIZE:-2}"
CP_SIZE="${CP_SIZE:-4}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-2}"
MAX_CONTEXT_LEN="${MAX_CONTEXT_LEN:-131072}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-8192}"
SERVER_CONCURRENCY="${SERVER_CONCURRENCY:-8}"
MODEL_SCRIPT="${MODEL_SCRIPT:-$SLIME_DIR/scripts/models/qwen3.5-27B.sh}"

mkdir -p "$SAVE_DIR"
LOG_FILE="$RUN_ROOT/run.log"

# Qwen3.8-27B uses the Qwen3.5-27B architecture definition. Smoke runs can
# select another compatible Qwen3.5 recipe (for example 9B) via MODEL_SCRIPT.
if [[ ! -f "$MODEL_SCRIPT" ]]; then
  echo "ERROR: model script not found: $MODEL_SCRIPT" >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$MODEL_SCRIPT"

CKPT_ARGS=(
  --hf-checkpoint "$HF_CHECKPOINT"
  --load "$REF_MODEL_PATH"
  --ref-load "$REF_MODEL_PATH"
  --save "$SAVE_DIR"
  --save-interval 50
  # The 512 GiB H200 nodes cannot materialize the fully-reshardable Adam
  # state without exceeding Ray's host-memory threshold. This comparison run
  # needs the trained weights, not an exactly resumable optimizer state.
  --no-save-optim
)

ROLLOUT_ARGS=(
  --custom-generate-function-path examples.coding_agent_rl.slime_sandbox_generate.generate
  --prompt-data "$PROMPT_DATA"
  --input-key prompt
  --label-key label
  --metadata-key metadata
  --apply-chat-template
  --rollout-shuffle
  --rollout-seed "${ROLLOUT_SEED:-42}"
  --num-rollout "${NUM_ROLLOUT:-100}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-8}"
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}"
  --rollout-max-context-len "$MAX_CONTEXT_LEN"
  --rollout-max-response-len "$MAX_RESPONSE_LEN"
  --rollout-temperature 1.0
  # The Codex/OpenAI adapter records sampled-token logprobs, but not Slime's
  # ragged nucleus-token replay data. Keep top-p disabled until it does.
  --rollout-top-p "${ROLLOUT_TOP_P:-1.0}"
  --rollout-stop-token-ids 248046 248044
  --num-steps-per-rollout 1
  --global-batch-size "${GLOBAL_BATCH_SIZE:-64}"
  --micro-batch-size 1
)
if [[ -n "${LOAD_DEBUG_ROLLOUT_DATA:-}" ]]; then
  ROLLOUT_ARGS+=(--load-debug-rollout-data "$LOAD_DEBUG_ROLLOUT_DATA")
  if [[ -n "${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}" ]]; then
    ROLLOUT_ARGS+=(--load-debug-rollout-data-subsample "$LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE")
  fi
fi

PERF_ARGS=(
  --tensor-model-parallel-size "$TP_SIZE"
  --sequence-parallel
  --pipeline-model-parallel-size "$PP_SIZE"
  --context-parallel-size "$CP_SIZE"
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --calculate-per-token-loss
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-8192}"
  --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:-1024}"
  --use-distributed-optimizer
)
if [[ -n "${DECODER_LAST_PIPELINE_NUM_LAYERS:-}" ]]; then
  PERF_ARGS+=(--decoder-last-pipeline-num-layers "$DECODER_LAST_PIPELINE_NUM_LAYERS")
fi

ALGO_ARGS=(
  --advantage-estimator grpo
  # Compute and report reference-model KL for parity diagnostics, but keep it
  # out of both the optimization loss and reward/advantage shaping.
  --use-kl-loss
  --kl-loss-coef 0
  --kl-loss-type low_var_kl
  --kl-coef 0
  --entropy-coef 0
  --eps-clip 0.2
  --disable-grpo-std-normalization
)

OPTIMIZER_ARGS=(
  --seed "${TRAIN_SEED:-1234}"
  --optimizer adam
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
)
case "${OPTIMIZER_CPU_OFFLOAD:-false}" in
  1|true|TRUE|yes|YES)
    OPTIMIZER_ARGS+=(
      --optimizer-cpu-offload
      --overlap-cpu-optimizer-d2h-h2d
      --use-precision-aware-optimizer
    )
    ;;
esac

SGLANG_ARGS=(
  --rollout-num-gpus-per-engine "$ROLLOUT_TP_SIZE"
  --sglang-server-concurrency "$SERVER_CONCURRENCY"
  --sglang-mem-fraction-static "${ROLLOUT_MEM_UTILIZATION:-0.75}"
  --sglang-mamba-scheduler-strategy extra_buffer
  --sglang-tool-call-parser qwen3_coder
  --sglang-reasoning-parser qwen3
  --router-policy "${ROUTER_POLICY:-manual}"
  --sglang-enable-cache-report
)

MISC_ARGS=(
  --attention-dropout 0
  --hidden-dropout 0
  # Keep an isolated non-finite GRPO batch from terminating the whole run.
  # Slime still detects the bad gradients, skips that optimizer update, and
  # clears them before continuing.
  --no-check-for-nan-in-loss-and-grad
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
)
if [[ "${SLIME_AGENT_COLOCATE:-1}" == 1 ]]; then
  MISC_ARGS+=(--colocate)
else
  : "${ROLLOUT_NUM_GPUS:?ROLLOUT_NUM_GPUS is required for non-colocated rollout}"
  MISC_ARGS+=(--rollout-num-gpus "$ROLLOUT_NUM_GPUS")
fi

export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${NCCL_SOCKET_IFNAME:-bond0}}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export TP_SOCKET_IFNAME="$GLOO_SOCKET_IFNAME"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export no_proxy="${no_proxy:-127.0.0.1},${MASTER_ADDR},${ADAPTER_PUBLIC_HOST:-}"
export NO_PROXY="$no_proxy"

ray stop --force || true
ray start --head --node-ip-address "$MASTER_ADDR" --num-gpus "${ACTOR_NUM_GPUS_PER_NODE:-8}" \
  --num-cpus "${SLIME_AGENT_RAY_NUM_CPUS:-80}" --port=6379 --disable-usage-stats \
  --dashboard-host=0.0.0.0 --dashboard-port=8265

python3 - "$MASTER_ADDR" "${RAY_NODE_COUNT:-4}" "${SLIME_AGENT_RAY_CLUSTER_WAIT_TIMEOUT_S:-900}" <<'PY'
import sys
import time
import ray

head, expected, timeout = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
deadline = time.monotonic() + timeout
ray.init(address=f"{head}:6379", logging_level="ERROR")
try:
    while True:
        alive = sum(node.get("Alive", False) for node in ray.nodes())
        print(f"Ray nodes ready: {alive}/{expected}", flush=True)
        if alive >= expected:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f"only {alive}/{expected} Ray nodes joined within {timeout}s")
        time.sleep(3)
finally:
    ray.shutdown()
PY

RUNTIME_ENV_JSON="$(python3 - <<'PY'
import json
import os

exact = {
    "ADAPTER_BIND_HOST", "ADAPTER_PORT", "ADAPTER_PUBLIC_HOST", "ADAPTER_PUBLIC_PORT",
    "GLOO_SOCKET_IFNAME", "MASTER_ADDR", "NCCL_SOCKET_IFNAME", "NO_PROXY",
    "OPEN_SANDBOX_API_KEY", "OPEN_SANDBOX_PROJECT", "PYTHONUNBUFFERED",
    "SAFACTORY_DOCKER_AUTHS", "SWE_AGENT", "SWE_AGENT_TIME_BUDGET_SEC",
    "SWE_BOOT_CONCURRENCY", "SWE_EVAL_TIMEOUT_SEC", "SWE_TRAIN_PROTOCOL",
    "SLIME_FORK_MERGE_MAX_RESPONSE_TOKENS", "TP_SOCKET_IFNAME", "no_proxy",
}
env = {
    key: value for key, value in os.environ.items()
    if key in exact or key.startswith("SLIME_AGENT_")
}
env["PYTHONPATH"] = "/root/slime:/root/Megatron-LM"
env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
env["NCCL_NVLS_ENABLE"] = "0"
print(json.dumps({"env_vars": env}))
PY
)"

cd "$SLIME_DIR"
ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="$RUNTIME_ENV_JSON" -- \
  python3 -B "$SCRIPT_DIR/slime_train_50step.py" \
  --actor-num-nodes "${ACTOR_NUM_NODES:-4}" \
  --actor-num-gpus-per-node "${ACTOR_NUM_GPUS_PER_NODE:-8}" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${ALGO_ARGS[@]}" \
  "${PERF_ARGS[@]}" \
  "${SGLANG_ARGS[@]}" \
  "${MISC_ARGS[@]}" \
  2>&1 | tee "$LOG_FILE"
