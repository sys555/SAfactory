#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/shared-storage-user/leishanzhe/repo/SAfactory
SLIME_ROOT=/root/slime
OPEN_SANDBOX_WHEELS="${SLIME_AGENT_OPEN_SANDBOX_WHEELS:-/mnt/shared-storage-user/leishanzhe/toolchain/opensandbox-wheels-py312}"
NVML_WHEELS="${SLIME_AGENT_NVML_WHEELS:-/mnt/shared-storage-user/leishanzhe/toolchain/slime-runtime-wheels-py312}"
NVML_VERSION="${SLIME_AGENT_NVML_VERSION:-13.595.45}"

python3 -B "${ROOT}/rl/examples/coding_agent/slime_train_50step.py" --check-data-root \
  "${DATA_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-35b}"

if ! python3 -c 'import httpx, importlib.metadata; assert importlib.metadata.version("opensandbox") == "0.1.9"' >/dev/null 2>&1; then
  python3 -m pip install --no-index --find-links "${OPEN_SANDBOX_WHEELS}" opensandbox==0.1.9
fi

# SGLang's NUMA discovery calls nvmlDeviceGetMemoryAffinity. The newer NVML
# binding bundled in this image removed that symbol, so use the validated
# binding already used by the native 27B recipe.
if ! python3 - "${NVML_VERSION}" <<'PY' >/dev/null 2>&1
import importlib.metadata
import sys

import pynvml

assert importlib.metadata.version("nvidia-ml-py") == sys.argv[1]
assert hasattr(pynvml, "NVML_AFFINITY_SCOPE_NODE")
assert hasattr(pynvml, "nvmlDeviceGetMemoryAffinity")
PY
then
  if [[ ! -d "${NVML_WHEELS}" ]]; then
    echo "Missing NVIDIA NVML wheel directory: ${NVML_WHEELS}" >&2
    exit 1
  fi
  python3 -m pip install --no-index --find-links "${NVML_WHEELS}" \
    --force-reinstall --no-deps "nvidia-ml-py==${NVML_VERSION}"
fi

python3 - "${NVML_VERSION}" <<'PY'
import importlib.metadata
import sys

import pynvml

version = importlib.metadata.version("nvidia-ml-py")
assert version == sys.argv[1], (version, sys.argv[1])
assert hasattr(pynvml, "NVML_AFFINITY_SCOPE_NODE")
assert hasattr(pynvml, "nvmlDeviceGetMemoryAffinity")
pynvml.nvmlInit()
try:
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    affinity = pynvml.nvmlDeviceGetMemoryAffinity(
        handle, 8, pynvml.NVML_AFFINITY_SCOPE_NODE
    )
finally:
    pynvml.nvmlShutdown()
print(f"NVIDIA NVML ready: version={version} affinity_words={len(affinity)}")
PY

PYTHONPATH="${SLIME_ROOT}:/root/Megatron-LM:${ROOT}" python3 -B - <<'PY'
from importlib.metadata import version
from types import SimpleNamespace

import torch

from slime.backends.megatron_utils.megatron_to_hf.qwen3_5 import convert_qwen3_5_to_hf
from slime_plugins.models.qwen3_5 import get_qwen3_5_spec

assert version("opensandbox") == "0.1.9"
assert version("transformer-engine") == "2.18.0"
assert callable(get_qwen3_5_spec)
converted = convert_qwen3_5_to_hf(
    SimpleNamespace(kv_channels=256, hidden_size=2048, num_attention_heads=16, num_query_groups=2),
    "module.module.decoder.layers.0.self_attention.linear_qkv.layer_norm_weight",
    torch.ones(2048),
)
assert [name for name, _ in converted] == ["model.language_model.layers.0.input_layernorm.weight"]
PY

