#!/usr/bin/env bash
# =============================================================================
# convert_hf_to_megatron_qwen3_5_9b.sh
# =============================================================================
# Standalone HF→Megatron checkpoint converter for Qwen3.5-9B (dense).
# Uses slime's convert_hf_to_torch_dist.py — only needs torchrun + Megatron.
# No Ray, no SGLang, no buffer server.
#
# Usage (on training machine with slime + Megatron):
#   SLIME_HOME=/root/slime bash rl/convert_hf_to_megatron_qwen3_5_9b.sh
#
# Output: /mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.5-9B_megatron
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

# --- Config ---
HF_CKPT_DIR="${QWEN3_5_9B_CKPT_DIR:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
OUTPUT_DIR="${QWEN3_5_9B_MEGATRON_DIR:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/Qwen3.5-9B_megatron}"
MODEL_SCRIPT="${QWEN3_5_9B_MODEL_SCRIPT:-${REPO_ROOT}/rl/scripts/qwen3.5-9B.sh}"
SLIME_HOME="${SLIME_HOME:-/root/slime}"
MEGATRON_HOME="${MEGATRON_HOME:-/root/Megatron-LM}"
NUM_GPUS="${NUM_GPUS:-1}"
TP_SIZE="${TP_SIZE:-1}"

# --- Preflight ---
if [[ ! -d "$HF_CKPT_DIR" ]]; then
  echo "ERROR: HF checkpoint not found: $HF_CKPT_DIR" >&2
  exit 1
fi
if [[ ! -f "$MODEL_SCRIPT" ]]; then
  echo "ERROR: model script not found: $MODEL_SCRIPT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "=== HF → Megatron conversion ==="
echo "  HF checkpoint : $HF_CKPT_DIR"
echo "  Output dir    : $OUTPUT_DIR"
echo "  Model script  : $MODEL_SCRIPT"
echo "  TP size       : $TP_SIZE"
echo "  GPUs          : $NUM_GPUS"
echo

# --- Source model args ---
source "$MODEL_SCRIPT"

# --- Run conversion via slime's convert tool ---
# convert_hf_to_torch_dist.py uses Megatron's parse_args, so it takes
# standard Megatron args + --hf-checkpoint + --save.
# It does NOT need --tokenizer-type/--tokenizer-model (those are for training).
export PYTHONPATH="${SLIME_HOME}:${MEGATRON_HOME}:${PYTHONPATH:-}"

torchrun --nproc_per_node="$NUM_GPUS" \
  "${SLIME_HOME}/tools/convert_hf_to_torch_dist.py" \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$HF_CKPT_DIR" \
  --save "$OUTPUT_DIR" \
  --tensor-model-parallel-size "$TP_SIZE" \
  --pipeline-model-parallel-size 1 \
  --make-vocab-size-divisible-by 1 \
  --seq-length 1 \
  --max-position-embeddings 262144 \
  --rotary-base 10000000 \
  --bf16 \
  --micro-batch-size 1 \
  --global-batch-size 1

echo ""
echo "=== Conversion complete ==="
echo "  Output: $OUTPUT_DIR"
echo "  Verify: ls -la $OUTPUT_DIR/"
