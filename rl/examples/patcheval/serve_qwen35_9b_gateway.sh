#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
CHECKPOINT="${QWEN3_5_9B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
SERVICE_NAME="${PATCHEVAL_GATEWAY_SERVICE_NAME:-safactory-patcheval-qwen35-9b-gateway}"
SERVICE_NAMESPACE="${PATCHEVAL_GATEWAY_SERVICE_NAMESPACE:-ailab-safeshared}"
GATEWAY_PORT="${PATCHEVAL_GATEWAY_PORT:-8400}"
MODEL_PORT="${PATCHEVAL_MODEL_PORT:-30000}"
PROXY_PORT="${PATCHEVAL_LLM_PROXY_PORT:-30090}"
RJOB_NAME="${KUBEBRAIN_RJOB_NAME:-${JOB_ID:-patcheval-qwen35-9b}}"
RUN_ROOT="${PATCHEVAL_9B_RUN_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/logs/patcheval-qwen35-9b-gateway/${RJOB_NAME}}"

[[ -f "${CHECKPOINT}/config.json" ]] || { echo "Missing checkpoint: ${CHECKPOINT}" >&2; exit 1; }
mkdir -p "${RUN_ROOT}"
export PYTHONPATH="${ROOT}/rl/patches:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export SAFACTORY_RL_PATCHES="${SAFACTORY_RL_PATCHES:+${SAFACTORY_RL_PATCHES},}pynvml_compat"

cleanup() {
  for pid in "${GATEWAY_PID:-}" "${PROXY_PID:-}" "${MODEL_PID:-}"; do
    [[ -n "${pid}" ]] && kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

python3 "${ROOT}/rl/examples/cyber_arena_qwen_schedule/ensure_rank0_gateway_service.py" \
  --name "${SERVICE_NAME}" --rjob-name "${RJOB_NAME}" \
  --namespace "${SERVICE_NAMESPACE}" --port "${GATEWAY_PORT}" \
  --replica-index "${KUBEBRAIN_REPLICA:-0}"

CUDA_VISIBLE_DEVICES=0 python3 -m sglang.launch_server \
  --model-path "${CHECKPOINT}" --served-model-name model \
  --host 0.0.0.0 --port "${MODEL_PORT}" --tp-size 1 --dtype bfloat16 \
  --context-length 65536 --mem-fraction-static 0.8 --max-running-requests 4 \
  --attention-backend fa3 --mamba-scheduler-strategy extra_buffer \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --cuda-graph-bs 1 2 4 \
  >"${RUN_ROOT}/sglang.log" 2>&1 &
MODEL_PID=$!

deadline=$((SECONDS + ${PATCHEVAL_MODEL_READY_TIMEOUT_S:-1800}))
until curl -fsS --max-time 10 "http://127.0.0.1:${MODEL_PORT}/v1/models" >/dev/null; do
  kill -0 "${MODEL_PID}" 2>/dev/null || { tail -200 "${RUN_ROOT}/sglang.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "SGLang did not become ready" >&2; tail -200 "${RUN_ROOT}/sglang.log"; exit 1; }
  sleep 3
done

python3 "${ROOT}/rl/standalone_llm_proxy.py" \
  --model-path "${CHECKPOINT}" \
  --remote-engine-url "http://127.0.0.1:${MODEL_PORT}" \
  --port "${PROXY_PORT}" --adapter qwen3_5 \
  >"${RUN_ROOT}/llm-proxy.log" 2>&1 &
PROXY_PID=$!

deadline=$((SECONDS + 300))
until curl -fsS --max-time 5 "http://127.0.0.1:${PROXY_PORT}/health" >/dev/null; do
  kill -0 "${PROXY_PID}" 2>/dev/null || { tail -200 "${RUN_ROOT}/llm-proxy.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "LLM proxy did not become ready" >&2; exit 1; }
  sleep 2
done

python3 - "${RUN_ROOT}/gateway.yaml" "${GATEWAY_PORT}" "${RUN_ROOT}/gateway.db" "${PROXY_PORT}" <<'PY'
import sys
from pathlib import Path
import yaml

path, port, database, proxy_port = sys.argv[1:]
config = {
    "listen_host": "0.0.0.0",
    "listen_port": int(port),
    "base_session_path": "/v1/sessions",
    "max_steps": 40,
    "storage_type": "sqlite",
    "storage_config": {"db_url": f"sqlite:///{database}"},
    "llm_routes": {
        "model": {
            "base_url": f"http://127.0.0.1:{proxy_port}/v1",
            "api_key": None,
            "supports_stream": True,
            "max_concurrency": 4,
        }
    },
}
Path(path).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY

python3 -m gateway --config "${RUN_ROOT}/gateway.yaml" >"${RUN_ROOT}/gateway.log" 2>&1 &
GATEWAY_PID=$!
deadline=$((SECONDS + 120))
until curl -fsS --max-time 5 "http://127.0.0.1:${GATEWAY_PORT}/readyz" >/dev/null; do
  kill -0 "${GATEWAY_PID}" 2>/dev/null || { tail -200 "${RUN_ROOT}/gateway.log"; exit 1; }
  (( SECONDS < deadline )) || { echo "Gateway did not become ready" >&2; exit 1; }
  sleep 2
done

echo "PatchEval 9B Gateway ready: ${SERVICE_NAME}.${SERVICE_NAMESPACE}.svc:${GATEWAY_PORT}"
touch "${RUN_ROOT}/READY"
wait "${GATEWAY_PID}"
