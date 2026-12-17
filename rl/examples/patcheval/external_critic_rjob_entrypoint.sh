#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
: "${NODE_RANK:?NODE_RANK is required}"
: "${PPO_RUN_ID:?PPO_RUN_ID is required}"
: "${PPO_ENV_FILE:?PPO_ENV_FILE is required}"

STATUS_ROOT="${PPO_STATUS_ROOT:-/mnt/shared-storage-user/evobox-share/leishanzhe/model/ppo-campaign-1123/.rjob-status}"
READY="${STATUS_ROOT}/${PPO_RUN_ID}.critic-conversion.ready"
FAILED="${STATUS_ROOT}/${PPO_RUN_ID}.critic-conversion.failed"
mkdir -p "${STATUS_ROOT}"

if [[ "${NODE_RANK}" == 0 ]]; then
  rm -f "${READY}" "${FAILED}"
  if ! bash "${ROOT}/rl/examples/patcheval/prepare_qwen38_27b_external_critic.sh"; then
    printf '%s\n' "critic conversion failed on rank 0" >"${FAILED}.tmp.$$"
    mv -f "${FAILED}.tmp.$$" "${FAILED}"
    exit 1
  fi
  printf '%s\n' ready >"${READY}.tmp.$$"
  mv -f "${READY}.tmp.$$" "${READY}"
else
  deadline=$((SECONDS + ${PATCHEVAL_CRITIC_CONVERSION_TIMEOUT_S:-21600}))
  until [[ -f "${READY}" ]]; do
    if [[ -f "${FAILED}" ]]; then
      echo "External critic conversion failed on rank 0" >&2
      exit 1
    fi
    (( SECONDS < deadline )) || {
      echo "Timed out waiting for external critic conversion: ${READY}" >&2
      exit 1
    }
    sleep 5
  done
fi

[[ -f "${READY}" ]] || { echo "Critic conversion did not publish its ready marker" >&2; exit 1; }
exec bash "${ROOT}/rl/examples/ppo_campaign_1123/rjob_entrypoint.sh"
