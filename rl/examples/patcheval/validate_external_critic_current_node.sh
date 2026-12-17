#!/usr/bin/env bash
# Run a model-load smoke test on an existing, idle H200. No job is submitted.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${HERE}/../../.." && pwd)"
export PYTHONPATH="${ROOT}:/root/slime:/root/Megatron-LM${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
: "${PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR:?set the completed checkpoint path}"
if [[ -n "${PATCHEVAL_WAIT_CONVERSION_PID:-}" ]]; then
  while kill -0 "${PATCHEVAL_WAIT_CONVERSION_PID}" 2>/dev/null; do sleep 5; done
fi
test -f "${PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR}/latest_checkpointed_iteration.txt"
HF="${PATCHEVAL_QWEN38_27B_BASE_HF_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"
source /root/slime/scripts/models/qwen3.5-27B.sh
exec torchrun --standalone --nproc_per_node=1 "${HERE}/validate_external_critic.py" \
  "${MODEL_ARGS[@]}" --hf-checkpoint "${HF}" --load "${PATCHEVAL_EXTERNAL_CRITIC_CONVERTED_DIR}" \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 --bf16 --seq-length 32 --padded-vocab-size 248832 \
  --no-load-optim --no-load-rng --finetune
