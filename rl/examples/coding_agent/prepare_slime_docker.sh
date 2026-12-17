#!/usr/bin/env bash
# Run inside each newly allocated training replica, before starting Ray.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET=/root/slime/examples/coding_agent_rl
BACKEND_NAME="${SLIME_AGENT_SANDBOX_BACKEND:-docker}"
DOCKER_BACKEND=/mnt/shared-storage-user/leishanzhe/repo/slime/examples/coding_agent_rl/docker_sandbox.py
SAFACTORY_BACKEND=/mnt/shared-storage-user/leishanzhe/repo/slime/examples/coding_agent_rl/safactory_sandbox.py
GENERATE_IMPL=/mnt/shared-storage-user/leishanzhe/repo/slime/examples/coding_agent_rl/generate.py
TRAJECTORY_MERGE="$SCRIPT_DIR/trajectory_merge.py"
CODEX_HARNESS=/mnt/shared-storage-user/leishanzhe/repo/slime/slime/agent/harness/codex.py
OPENAI_ADAPTER=/mnt/shared-storage-user/leishanzhe/repo/slime/slime/agent/adapters/openai.py
COMMON_ADAPTER=/mnt/shared-storage-user/leishanzhe/repo/slime/slime/agent/adapters/common.py
WHEELS=/mnt/shared-storage-user/leishanzhe/toolchain/slime-docker-wheels-py312
OPEN_SANDBOX_WHEELS="${SLIME_AGENT_OPEN_SANDBOX_WHEELS:-/mnt/shared-storage-user/leishanzhe/toolchain/opensandbox-wheels-py312}"
NVML_WHEELS="${SLIME_AGENT_NVML_WHEELS:-/mnt/shared-storage-user/leishanzhe/toolchain/slime-runtime-wheels-py312}"
NVML_VERSION="${SLIME_AGENT_NVML_VERSION:-13.595.45}"

python3 -B "$SCRIPT_DIR/slime_train_50step.py" --check-data-root \
  "${DATA_ROOT:-/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-27b-codex}"

if [[ ! -d "$TARGET" || ! -f "$DOCKER_BACKEND" || ! -f "$SAFACTORY_BACKEND" \
      || ! -f "$GENERATE_IMPL" || ! -f "$TRAJECTORY_MERGE" \
      || ! -f "$CODEX_HARNESS" || ! -f "$OPENAI_ADAPTER" || ! -f "$COMMON_ADAPTER" ]]; then
  echo "ERROR: missing coding_agent_rl example, sandbox backend, or Codex runtime source" >&2
  exit 1
fi

case "$BACKEND_NAME" in
  docker)
    if ! python3 -c 'import docker' >/dev/null 2>&1; then
      python3 -m pip install --no-index --find-links "$WHEELS" docker==7.1.0
    fi
    ;;
  safactory)
    : "${OPEN_SANDBOX_API_KEY:?OPEN_SANDBOX_API_KEY is required for safactory backend}"
    : "${OPEN_SANDBOX_PROJECT:?OPEN_SANDBOX_PROJECT is required for safactory backend}"
    if ! python3 -c 'import httpx, importlib.metadata; assert importlib.metadata.version("opensandbox") == "0.1.9"' >/dev/null 2>&1; then
      if [[ -d "$OPEN_SANDBOX_WHEELS" ]]; then
        python3 -m pip install --no-index --find-links "$OPEN_SANDBOX_WHEELS" opensandbox==0.1.9
      else
        echo "ERROR: missing OpenSandbox wheel directory: $OPEN_SANDBOX_WHEELS" >&2
        exit 1
      fi
    fi
    ;;
  e2b) ;;
  *)
    echo "ERROR: unsupported SLIME_AGENT_SANDBOX_BACKEND=$BACKEND_NAME" >&2
    exit 1
    ;;
esac

# SGLang's NUMA discovery needs nvmlDeviceGetMemoryAffinity. The image's
# nvidia-ml-py 13.610.43 omits that API, while 13.595.45 provides it and has
# been exercised on all eight H200s. Pin the official binding itself; this is
# a runtime dependency repair and does not alter model or RL math.
if ! python3 - "$NVML_VERSION" <<'PY' >/dev/null 2>&1
import importlib.metadata
import sys

import pynvml

assert importlib.metadata.version("nvidia-ml-py") == sys.argv[1]
assert hasattr(pynvml, "NVML_AFFINITY_SCOPE_NODE")
assert hasattr(pynvml, "nvmlDeviceGetMemoryAffinity")
PY
then
  if [[ ! -d "$NVML_WHEELS" ]]; then
    echo "ERROR: missing NVIDIA NVML wheel directory: $NVML_WHEELS" >&2
    exit 1
  fi
  python3 -m pip install --no-index --find-links "$NVML_WHEELS" \
    --force-reinstall --no-deps "nvidia-ml-py==$NVML_VERSION"
fi

python3 - "$NVML_VERSION" <<'PY'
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
print(
    "NVIDIA NVML ready:",
    f"version={version}",
    f"module={pynvml.__file__}",
    f"affinity_words={len(affinity)}",
)
PY

install -m 0644 "$DOCKER_BACKEND" "$TARGET/docker_sandbox.py"
install -m 0644 "$SAFACTORY_BACKEND" "$TARGET/safactory_sandbox.py"
install -m 0644 "$GENERATE_IMPL" "$TARGET/generate.py"
install -m 0644 "$TRAJECTORY_MERGE" "$TARGET/trajectory_merge.py"
install -m 0644 "$SCRIPT_DIR/slime_sandbox_generate.py" "$TARGET/slime_sandbox_generate.py"
# The image predates Codex 0.162.1's native-bundle and Responses API support.
# These are agent transport files only; model, reward and RL math stay native.
install -m 0644 "$CODEX_HARNESS" /root/slime/slime/agent/harness/codex.py
install -m 0644 "$OPENAI_ADAPTER" /root/slime/slime/agent/adapters/openai.py
install -m 0644 "$COMMON_ADAPTER" /root/slime/slime/agent/adapters/common.py

PYTHONPATH="/root/slime:/root/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}" python3 -B - <<'PY'
import os
from examples.coding_agent_rl import slime_sandbox_generate as rollout
from examples.coding_agent_rl.docker_sandbox import SandboxBackend
from slime.agent.adapters import OpenAIAdapter
from slime.agent.harness import CodexHarness
from slime.backends.megatron_utils.megatron_to_hf.qwen3_5 import convert_qwen3_5_to_hf
from slime_plugins.models.qwen3_5 import get_qwen3_5_spec
from types import SimpleNamespace
import torch

assert rollout.original.E2BSandbox is SandboxBackend
assert rollout.original.swe.E2BSandbox is SandboxBackend
assert rollout.original.AGENT_NAME == "codex"
assert rollout.original.HARNESS_CLS is CodexHarness
assert rollout.original.ADAPTER_CLS is OpenAIAdapter
assert callable(rollout.generate)
assert callable(get_qwen3_5_spec)
converted = convert_qwen3_5_to_hf(
    SimpleNamespace(kv_channels=256, hidden_size=2048, num_attention_heads=16, num_query_groups=2),
    "module.module.decoder.layers.0.self_attention.linear_qkv.layer_norm_weight",
    torch.ones(2048),
)
assert [name for name, _ in converted] == ["model.language_model.layers.0.input_layernorm.weight"]
backend = os.environ.get("SLIME_AGENT_SANDBOX_BACKEND", "docker")
if backend == "docker":
    client = SandboxBackend._get_client()
    if not client.ping():
        raise RuntimeError("Docker daemon ping failed")
    print("Docker sandbox ready:", SandboxBackend._docker_host())
else:
    print("Sandbox backend ready:", backend, SandboxBackend.__name__)
PY

touch /tmp/slime-sandbox-32gpu.ready
