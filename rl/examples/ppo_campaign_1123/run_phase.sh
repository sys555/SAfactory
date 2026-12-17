#!/usr/bin/env bash
set -euo pipefail

PPO_PHASE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PPO_PHASE_REPO_ROOT="$(cd -- "${PPO_PHASE_SCRIPT_DIR}/../../.." &>/dev/null && pwd)"
ENV_FILE="${1:?usage: run_phase.sh ENV_FILE}"

# Source once here so both child launchers inherit one stable run directory.
# shellcheck disable=SC1090
source "${ENV_FILE}"
export AIEVOBOX_RUN_DIR="${AIEVOBOX_RUN_DIR:-${LOG_ROOT}/${PPO_RUN_ID:-manual-phase}}"
mkdir -p "${AIEVOBOX_RUN_DIR}"

if [[ "${PPO_USE_MEGATRON_ROLE_CONFIG:-false}" == true ]]; then
  export MEGATRON_CONFIG_PATH="${MEGATRON_CONFIG_PATH:-${AIEVOBOX_RUN_DIR}/megatron_ppo_roles.yaml}"
  python3 "${PPO_PHASE_SCRIPT_DIR}/render_megatron_ppo_config.py" \
    --output "${MEGATRON_CONFIG_PATH}" \
    --actor-load "${LOAD_DIR}" \
    --actor-save "${SAVE_DIR}" \
    --actor-lr "${LR}" \
    --critic-load "${PPO_CRITIC_LOAD_DIR}" \
    --critic-save "${PPO_CRITIC_SAVE_DIR}" \
    --critic-lr "${PPO_CRITIC_LR}" \
    --critic-lr-warmup-iters "${PPO_CRITIC_LR_WARMUP_ITERS}"
fi

preflight_args=("${ENV_FILE}")
if [[ "${PPO_SCHEDULE_EXTERNAL_GPUS}" -gt 0 ]]; then
  preflight_args+=(--check-opponent)
fi
bash "${PPO_PHASE_SCRIPT_DIR}/preflight.sh" "${preflight_args[@]}"

if [[ "${2:-}" == --preflight ]]; then
  exit 0
fi

bash "${PPO_PHASE_REPO_ROOT}/rl/run_buffer_server.sh" "${ENV_FILE}" \
  >"${AIEVOBOX_RUN_DIR}/buffer-launcher.log" 2>&1 &
BUFFER_PID=$!
cleanup() {
  kill "${BUFFER_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

deadline=$((SECONDS + ${PPO_BUFFER_READY_TIMEOUT_S:-900}))
until curl -fsS "http://${BUFFER_SERVER_HOST}:${BUFFER_SERVER_PORT}/health" >/dev/null; do
  kill -0 "${BUFFER_PID}" 2>/dev/null || {
    echo "Buffer Server exited before becoming healthy" >&2
    wait "${BUFFER_PID}"
  }
  (( SECONDS < deadline )) || {
    echo "Buffer Server did not become healthy before timeout" >&2
    exit 1
  }
  sleep 3
done

bash "${PPO_PHASE_REPO_ROOT}/rl/run_slime_generator.sh" "${ENV_FILE}"
