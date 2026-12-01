"""Monkey-patch: pynvml compatibility for SGLang NUMA detection.

SGLang's numa_utils._query_numa_node_for_gpu calls two things that newer
nvidia-ml-py (pynvml) releases removed/renamed:

  1. pynvml.NVML_AFFINITY_SCOPE_NODE          (constant)
  2. pynvml.nvmlDeviceGetMemoryAffinity(...)   (function)

Without them SGLang server startup crashes with AttributeError on worker
nodes, killing the rollout engine ("Server process terminated unexpectedly").

Fix: define the missing constant and a wrapper that delegates to
nvmlDeviceGetCpuAffinity (same signature shape: handle + count). NUMA
binding is only a performance hint, so a CPU-affinity stand-in is safe
and keeps SGLang launching.
"""
import logging

logger = logging.getLogger(__name__)

try:
    import pynvml

    # 1. Missing constant — NVML_AFFINITY_SCOPE_NODE == 0 (NUMA scope).
    if not hasattr(pynvml, "NVML_AFFINITY_SCOPE_NODE"):
        pynvml.NVML_AFFINITY_SCOPE_NODE = 0
        logger.info("Patched pynvml: added NVML_AFFINITY_SCOPE_NODE = 0")

    # 2. Missing function — wrap nvmlDeviceGetCpuAffinity.
    if not hasattr(pynvml, "nvmlDeviceGetMemoryAffinity"):
        if hasattr(pynvml, "nvmlDeviceGetCpuAffinity"):
            _orig_get_cpu_affinity = pynvml.nvmlDeviceGetCpuAffinity

            def _memory_affinity_wrapper(handle, count=None, scope=None, *args, **kwargs):
                # nvmlDeviceGetMemoryAffinity(handle, count, scope) ->
                # nvmlDeviceGetCpuAffinity(handle, count). Fall back to a
                # small bitmask size if count isn't supplied. The scope has
                # no equivalent in the CPU-affinity API.
                del scope
                if count is None:
                    # Try to pull count from positional/keyword args.
                    count = args[0] if args else kwargs.get("cpuSetSize", 1)
                return _orig_get_cpu_affinity(handle, count)

            pynvml.nvmlDeviceGetMemoryAffinity = _memory_affinity_wrapper
            logger.info(
                "Patched pynvml: aliased nvmlDeviceGetMemoryAffinity -> "
                "nvmlDeviceGetCpuAffinity wrapper"
            )
        else:
            # Neither available — no-op returning an empty set so SGLang's
            # numa code falls back to default rather than crashing.
            def _noop_memory_affinity(*args, **kwargs):
                return []

            pynvml.nvmlDeviceGetMemoryAffinity = _noop_memory_affinity
            logger.info(
                "Patched pynvml: added no-op nvmlDeviceGetMemoryAffinity "
                "(no nvmlDeviceGetCpuAffinity either)"
            )
except ImportError:
    # pynvml not installed in this environment — nothing to patch.
    pass
except Exception as _e:
    import sys
    print(f"[pynvml_compat] WARNING: failed to patch: {_e}", file=sys.stderr)
