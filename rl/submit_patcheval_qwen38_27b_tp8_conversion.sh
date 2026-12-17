#!/usr/bin/env bash
set -euo pipefail

ROOT="${SAFACTORY_ROOT:-/mnt/shared-storage-user/leishanzhe/repo/SAfactory}"
JOB_NAME="${CONVERT_RJOB_NAME:-patcheval-qwen27b-convert-tp8-1201-v3}"
TRAIN_IMAGE="${CONVERT_IMAGE:-registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/szsz:slime-v0.4.0-safactory-v2-sm90-20261112}"

exec rjob submit \
  --name="${JOB_NAME}" \
  --metadata-name="${JOB_NAME}" \
  --namespace="${CONVERT_RJOB_NAMESPACE:-ailab-evobox}" \
  --gpu=1 \
  --memory=512000 \
  --cpu=16 \
  --enable-sshd \
  --charged-group="${CONVERT_CHARGED_GROUP:-evobox_gpu_pool}" \
  --private-machine=group \
  --mount=gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share \
  --mount=gpfs://gpfs2/evobox-share-gpfs2:/mnt/shared-storage-user/evobox-share-gpfs2 \
  --mount=gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe \
  --mount=gpfs://gpfs2/gpfs2-shared-public:/mnt/shared-storage-gpfs2/gpfs2-shared-public \
  --mount=gpfs://gpfs2/adpc-share:/mnt/shared-storage-gpfs2/adpc-share \
  --image="${TRAIN_IMAGE}" \
  --custom-resources brainpp.cn/fuse=1 \
  --preemptible=no \
  -- bash "${ROOT}/rl/convert_patcheval_qwen38_27b_tp8.sh"
