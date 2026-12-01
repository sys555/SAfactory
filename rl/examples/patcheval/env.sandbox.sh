#!/usr/bin/env bash
# Sandbox rollout with the existing 27B PPO training topology.
_patcheval_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_patcheval_secrets="${PATCHEVAL_SANDBOX_SECRETS_FILE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env}"
if [[ -f "${_patcheval_secrets}" ]]; then
  set -a
  source "${_patcheval_secrets}"
  set +a
fi
_patcheval_gateway="${PATCHEVAL_SANDBOX_GATEWAY_BASE_URL:-${GATEWAY_BASE_URL:-http://s-20261110152952-mqpjz.ailab-evobox.pjh-service.org.cn/v1/sessions}}"
export OPEN_SANDBOX_PROJECT="${OPEN_SANDBOX_PROJECT:-ailab-evobox}"
if [[ -z "${OPEN_SANDBOX_API_KEY:-}" ]]; then
  echo 'Missing OPEN_SANDBOX_API_KEY' >&2
  return 1 2>/dev/null || exit 1
fi
if [[ -z "${_patcheval_gateway}" ]]; then
  echo 'Set PATCHEVAL_SANDBOX_GATEWAY_BASE_URL to a Sandbox-reachable /v1/sessions URL' >&2
  return 1 2>/dev/null || exit 1
fi
export PATCHEVAL_CONFIG_MODE=sandbox
# Keep PatchEval 27B actor/critic checkpoints on the dedicated adpc-share
# volume.  The run id is part of the path so separate runs never collide.
_patcheval_run_id="${PPO_RUN_ID:-patcheval-qwen3_8_27b}"
_patcheval_output_root="${PPO_OUTPUT_ROOT:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/patcheval-ppo}"
export PATCHEVAL_SAVE_DIR="${PATCHEVAL_SAVE_DIR:-${_patcheval_output_root}/${_patcheval_run_id}/actor}"
export PPO_CRITIC_SAVE_DIR="${PPO_CRITIC_SAVE_DIR:-${_patcheval_output_root}/${_patcheval_run_id}/critic}"
# The proxy's proposed upstream service uses port 8400; the training Gateway
# listens on the same port so the rank-0 service can route without translation.
export PATCHEVAL_GATEWAY_PORT="${PATCHEVAL_GATEWAY_PORT:-8400}"
source "${_patcheval_dir}/env.rjob.sh" || { return 1 2>/dev/null || exit 1; }
export AIEVOBOX_MODE=sandbox
unset AIEVOBOX_RJOB_CONFIG
export AIEVOBOX_AGENT_CONFIG="${PATCH_EVAL_GENERATED_DIR}/patcheval_config.sandbox.yaml"
export AIEVOBOX_AGENT_START_CONFIG="${PATCH_EVAL_GENERATED_DIR}/patcheval_start.sandbox.yaml"
export AIEVOBOX_GATEWAY_BASE_URL="${_patcheval_gateway%/}"
export AIEVOBOX_GATEWAY_AUTOSTART=1
export AIEVOBOX_AGENT_START_TIMEOUT_S="${PATCHEVAL_SANDBOX_AGENT_START_TIMEOUT_S:-4200}"
export AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S="${AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S:-3600}"
_patcheval_runtime_dir="${PATCHEVAL_SANDBOX_RUNTIME_DIR:-${LOG_ROOT}/sandbox-runtime}"
python3 "${REPO_ROOT}/rl/examples/coding_agent/prepare_safactory_v2_runtime.py" \
  --template "${REPO_ROOT}/rl/examples/coding_agent/config.safactory_v2.yaml" \
  --gateway-base-url "${AIEVOBOX_GATEWAY_BASE_URL}" --output-dir "${_patcheval_runtime_dir}" \
  || { return 1 2>/dev/null || exit 1; }
export AIEVOBOX_SANDBOX_CONFIG="${_patcheval_runtime_dir}/config.safactory_v2.yaml"
