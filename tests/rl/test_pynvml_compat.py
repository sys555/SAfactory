from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path


def test_memory_affinity_wrapper_uses_nvml_count_argument(monkeypatch) -> None:
    calls = []
    fake_pynvml = types.ModuleType("pynvml")

    def get_cpu_affinity(handle, count):
        calls.append((handle, count))
        return [7]

    fake_pynvml.nvmlDeviceGetCpuAffinity = get_cpu_affinity
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    patch = Path(__file__).resolve().parents[2] / "rl" / "patches" / "pynvml_compat.py"
    runpy.run_path(str(patch))

    assert fake_pynvml.NVML_AFFINITY_SCOPE_NODE == 0
    assert fake_pynvml.nvmlDeviceGetMemoryAffinity("gpu", 8, 0) == [7]
    assert calls == [("gpu", 8)]
