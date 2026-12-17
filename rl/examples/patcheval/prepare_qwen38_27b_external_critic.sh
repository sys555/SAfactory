#!/usr/bin/env bash
set -euo pipefail

PATCH_EXTERNAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PATCH_EXTERNAL_ROOT="$(cd -- "${PATCH_EXTERNAL_DIR}/../../.." &>/dev/null && pwd)"
CRITIC_SOURCE="${PATCHEVAL_EXTERNAL_CRITIC_SOURCE:-/mnt/shared-storage-gpfs2/adpc-share/liuyicong/weight_slime_qwen27b}"
CRITIC_OUTPUT="${PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/Qwen3.8-27B-liuyicong-critic-qg4-native-v2}"
CRITIC_REFERENCE="${PATCHEVAL_EXTERNAL_CRITIC_REFERENCE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron}"
export PYTHONPATH="/root/Megatron-LM${PYTHONPATH:+:${PYTHONPATH}}"

# CPU-only conversion; run with PyTorch installed and sufficient host RAM.
# The source checkpoint is read-only. The converter rejects nonempty output
# directories. A completed matching conversion is reused only after native
# readback validation; an incomplete or different conversion still fails.
exec "${PATCHEVAL_CONVERSION_PYTHON:-python3}" \
  "${PATCH_EXTERNAL_ROOT}/rl/convert_patcheval_critic_qg8.py" \
  --model-role critic --source "${CRITIC_SOURCE}" --output "${CRITIC_OUTPUT}" \
  --source-query-groups 4 --target-query-groups 4 --reference "${CRITIC_REFERENCE}" \
  --reuse-verified "$@"
