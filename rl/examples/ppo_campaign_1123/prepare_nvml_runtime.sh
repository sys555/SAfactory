#!/usr/bin/env bash
set -euo pipefail

NVML_WHEELS="${SLIME_AGENT_NVML_WHEELS:-/mnt/shared-storage-user/leishanzhe/toolchain/slime-runtime-wheels-py312}"
NVML_VERSION="${SLIME_AGENT_NVML_VERSION:-13.595.45}"

# The training image ships nvidia-ml-py 13.610.43, which is missing the NUMA
# affinity API used by SGLang. Use the version validated by the successful
# SWE 9B PPO runs so Ray and SGLang start with one known runtime binding.
if ! python3 - "${NVML_VERSION}" <<'PY' >/dev/null 2>&1
import importlib.metadata
import sys

import pynvml

assert importlib.metadata.version("nvidia-ml-py") == sys.argv[1]
assert hasattr(pynvml, "NVML_AFFINITY_SCOPE_NODE")
assert hasattr(pynvml, "nvmlDeviceGetMemoryAffinity")
PY
then
  [[ -d "${NVML_WHEELS}" ]] || {
    echo "Missing NVIDIA NVML wheel directory: ${NVML_WHEELS}" >&2
    exit 1
  }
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
