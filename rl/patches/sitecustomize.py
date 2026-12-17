"""Load only explicitly requested RL compatibility patches.

Python imports ``sitecustomize`` automatically when this directory is on
``PYTHONPATH``. Set ``SAFACTORY_RL_PATCHES`` to a comma-separated allowlist;
an unset or empty value deliberately loads no patches.
"""

from __future__ import annotations

import importlib
import os
import sys


_AVAILABLE_PATCHES = {
    "exclusive_gpu_topology",
    "force_log_probs_recompute",
    "fused_vocab_logprob",
    "gdn_packed_seq",
    "log_probs_fallback",
    "pynvml_compat",
    "spread_placement",
    "sglang_responses_usage_compat",
}

# A failed force-recompute patch would silently change the training algorithm,
# so requesting it must make startup fail closed on an incompatible Slime.
_REQUIRED_PATCHES = {
    "exclusive_gpu_topology",
    "force_log_probs_recompute",
    "sglang_responses_usage_compat",
}


def _requested_patches() -> list[str]:
    return [
        name.strip()
        for name in os.environ.get("SAFACTORY_RL_PATCHES", "").split(",")
        if name.strip()
    ]


for _patch_name in _requested_patches():
    if _patch_name not in _AVAILABLE_PATCHES:
        print(
            f"[sitecustomize] WARNING: unknown RL patch {_patch_name!r}; skipping",
            file=sys.stderr,
        )
        continue
    try:
        importlib.import_module(_patch_name)
    except Exception as _error:
        print(
            f"[sitecustomize] WARNING: {_patch_name} failed to load: {_error}",
            file=sys.stderr,
        )
        if _patch_name in _REQUIRED_PATCHES:
            raise
