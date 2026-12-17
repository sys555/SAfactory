#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
STAMP="$(date +%Y%m%d-%H%M%S)"
JOB_NAME="${CONVERT_RJOB_NAME:-patch27b-critic-native-${STAMP}}"
conversion_env=("PYTHONUNBUFFERED=1" "OMP_NUM_THREADS=8")
for setting in PATCHEVAL_EXTERNAL_CRITIC_SOURCE PATCHEVAL_EXTERNAL_CRITIC_REFERENCE \
  PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR; do
  if [[ -n "${!setting:-}" ]]; then
    conversion_env+=("${setting}=${!setting}")
  fi
done

# Native conversion and complete tensor equality validation run on CPU inside
# an 8-GPU validation node, matching the TP=4/PP=2 critic topology. The
# converter itself remains single-process; the extra GPUs reserve the correct
# node class for the subsequent model-load smoke test.
exec rjob submit \
  --name="${JOB_NAME}" --metadata-name="${JOB_NAME}" --namespace=ailab-safeshared \
  --gpu=8 --cpu=32 --memory=256000 --enable-sshd \
  --charged-group=safeshared_sp_gpu --private-machine=group \
  -e "${conversion_env[@]}" \
  --mount=gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share \
  --mount=gpfs://gpfs2/evobox-share-gpfs2:/mnt/shared-storage-user/evobox-share-gpfs2 \
  --mount=gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe \
  --mount=gpfs://gpfs2/adpc-share:/mnt/shared-storage-gpfs2/adpc-share \
  --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
  --image=registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/szsz:slime-v0.4.0-safactory-v2-sm90-20261112 \
  --custom-resources brainpp.cn/fuse=1 --preemptible=no \
  -- bash "${ROOT}/rl/examples/patcheval/convert_and_validate_external_critic.sh"
