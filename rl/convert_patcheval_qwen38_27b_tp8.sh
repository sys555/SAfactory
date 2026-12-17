#!/usr/bin/env bash
set -euo pipefail

ROOT="${SAFACTORY_ROOT:-/mnt/shared-storage-user/leishanzhe/repo/SAfactory}"
SLIME_HOME="${SLIME_HOME:-/root/slime}"
MEGATRON_HOME="${MEGATRON_HOME:-/root/Megatron-LM}"
HF_SOURCE="${HF_SOURCE:-/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0}"
ACTOR_SOURCE="${ACTOR_SOURCE:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/qwen3_8_27b_megatron}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/shared-storage-gpfs2/adpc-share/leishanzhe/model}"

HF_QG8="${HF_QG8:-${OUTPUT_ROOT}/Qwen3.8-27B-qg8-hf}"
ACTOR_MODEL_ONLY="${ACTOR_MODEL_ONLY:-${OUTPUT_ROOT}/Qwen3.8-27B-qg8-model-only}"
ACTOR_TP8="${ACTOR_TP8:-${OUTPUT_ROOT}/Qwen3.8-27B-qg8-megatron-tp8}"
MODEL_SCRIPT="${MODEL_SCRIPT:-${ROOT}/rl/scripts/qwen3.5-27B-qg8.sh}"
EAGER_TP8_RESHARD="${EAGER_TP8_RESHARD:-false}"

for required in "${ROOT}" "${SLIME_HOME}" "${MEGATRON_HOME}" "${HF_SOURCE}" "${ACTOR_SOURCE}"; do
  [[ -e "${required}" ]] || { echo "missing required path: ${required}" >&2; exit 1; }
done
mkdir -p "${OUTPUT_ROOT}"

export PYTHONPATH="${ROOT}:${SLIME_HOME}:${MEGATRON_HOME}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTHONUNBUFFERED=1

if [[ ! -f "${HF_QG8}/qg8_conversion.json" ]]; then
  python3 "${ROOT}/rl/convert_qwen35_27b_qg8_hf.py" \
    --source "${HF_SOURCE}" \
    --output "${HF_QG8}" \
    --target-kv-heads 8
else
  echo "HF qgroups=8 checkpoint already complete: ${HF_QG8}"
fi

if [[ ! -f "${ACTOR_MODEL_ONLY}/qg8_conversion.json" ]]; then
  python3 "${ROOT}/rl/convert_patcheval_critic_qg8.py" \
    --model-role actor \
    --source "${ACTOR_SOURCE}" \
    --output "${ACTOR_MODEL_ONLY}" --reference "${ACTOR_SOURCE}"
else
  echo "actor model-only qgroups=8 checkpoint already complete: ${ACTOR_MODEL_ONLY}"
fi

case "${EAGER_TP8_RESHARD}" in
  1|true|TRUE|yes|YES)
    # This optional optimization needs eight processes/GPUs because the target
    # Megatron model-parallel world is TP=8. Training can instead load the
    # topology-neutral model-only DCP directly and reshard it on first load.
    # shellcheck disable=SC1090
    source "${MODEL_SCRIPT}"
    if [[ ! -f "${ACTOR_TP8}/release/.metadata" ]]; then
      torchrun --nproc_per_node=8 \
        "${ROOT}/rl/reshard_checkpoint.py" \
        "${MODEL_ARGS[@]}" \
        --model-role actor \
        --hf-checkpoint "${HF_QG8}" \
        --load "${ACTOR_MODEL_ONLY}" \
        --save "${ACTOR_TP8}" \
        --tensor-model-parallel-size 8 \
        --pipeline-model-parallel-size 1 \
        --context-parallel-size 1 \
        --expert-model-parallel-size 1 \
        --expert-tensor-parallel-size 1 \
        --make-vocab-size-divisible-by 1 \
        --seq-length 1 \
        --max-position-embeddings 262144 \
        --sequence-parallel \
        --no-load-optim \
        --no-load-rng \
        --finetune \
        --bf16
    else
      echo "actor TP=8 checkpoint already complete: ${ACTOR_TP8}"
    fi
    ACTOR_LOAD="${ACTOR_TP8}"
    ;;
  *)
    ACTOR_LOAD="${ACTOR_MODEL_ONLY}"
    echo "skipping optional eager TP=8 reshard; training will reshard model-only DCP on load"
    ;;
esac

python3 - "${HF_QG8}" "${ACTOR_MODEL_ONLY}" "${ACTOR_LOAD}" <<'PY'
import json
import sys
from pathlib import Path

hf, model_only, actor = map(Path, sys.argv[1:])
config = json.loads((hf / "config.json").read_text())
text_config = config.get("text_config", config)
assert text_config["num_key_value_heads"] == 8, text_config["num_key_value_heads"]
manifest = json.loads((model_only / "qg8_conversion.json").read_text())
assert manifest["model_role"] == "actor", manifest
assert manifest["target_query_groups"] == 8, manifest
tracker = (actor / "latest_checkpointed_iteration.txt").read_text().strip()
iteration = actor / ("release" if tracker == "release" else f"iter_{int(tracker):07d}")
assert (iteration / ".metadata").is_file(), iteration
print("conversion complete")
print(f"rollout HF: {hf}")
print(f"actor load: {actor}")
PY
