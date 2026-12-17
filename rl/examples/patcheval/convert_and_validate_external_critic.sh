#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${HERE}/../../.." && pwd)"
export PYTHONPATH="${ROOT}:/root/slime:/root/Megatron-LM${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
CRITIC="${PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model/Qwen3.8-27B-liuyicong-critic-qg4-native-v2}"
HF="${PATCHEVAL_QWEN38_27B_BASE_HF_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"

bash "${HERE}/prepare_qwen38_27b_external_critic.sh"
source /root/slime/scripts/models/qwen3.5-27B.sh
exec torchrun --standalone --nproc_per_node=8 "${HERE}/validate_external_critic.py" \
  "${MODEL_ARGS[@]}" --hf-checkpoint "${HF}" --load "${CRITIC}" \
  --tensor-model-parallel-size 4 --pipeline-model-parallel-size 2 \
  --context-parallel-size 1 --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 --sequence-parallel --bf16 \
  --seq-length 32 --padded-vocab-size 248832 --no-load-optim --no-load-rng --finetune
