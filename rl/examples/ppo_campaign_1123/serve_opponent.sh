#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
CHECKPOINT="${1:?usage: serve_opponent.sh HF_CHECKPOINT [PORT]}"
PORT="${2:-30000}"
[[ -f "${CHECKPOINT}/config.json" ]] || {
  echo "Frozen opponent must be an HF/SGLang checkpoint: ${CHECKPOINT}" >&2
  exit 1
}

# The training image's pynvml may not expose the NUMA-affinity API used by
# SGLang. Load SAfactory's compatibility patch before SGLang is imported.
export PYTHONPATH="${REPO_ROOT}/rl/patches${PYTHONPATH:+:${PYTHONPATH}}"
case ",${SAFACTORY_RL_PATCHES:-}," in
  *,pynvml_compat,*) ;;
  *) export SAFACTORY_RL_PATCHES="${SAFACTORY_RL_PATCHES:+${SAFACTORY_RL_PATCHES},}pynvml_compat" ;;
esac

exec python -m sglang.launch_server \
  --model-path "${CHECKPOINT}" \
  --served-model-name cyber-opponent \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tp-size "${CYBER_OPPONENT_TP_SIZE:-4}" \
  --dtype bfloat16 \
  --context-length "${CYBER_OPPONENT_CONTEXT_LENGTH:-65536}" \
  --mem-fraction-static "${CYBER_OPPONENT_MEM_FRACTION:-0.8}" \
  --max-running-requests "${CYBER_OPPONENT_MAX_RUNNING_REQUESTS:-4}" \
  --attention-backend fa3 \
  --mamba-scheduler-strategy extra_buffer \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --cuda-graph-bs 1 2 4

