from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import pytest


_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "rl"
    / "patches"
    / "force_log_probs_recompute.py"
)


def _load_patch():
    class FakeMegatronTrainRayActor:
        def train_actor(self):
            can_reuse_log_probs_in_loss = (
                True
            )
            return can_reuse_log_probs_in_loss

    slime = ModuleType("slime")
    backends = ModuleType("slime.backends")
    megatron_utils = ModuleType("slime.backends.megatron_utils")
    actor = ModuleType("slime.backends.megatron_utils.actor")
    actor.__file__ = "/fake/slime/backends/megatron_utils/actor.py"
    actor.MegatronTrainRayActor = FakeMegatronTrainRayActor
    megatron_utils.actor = actor

    modules = {
        "slime": slime,
        "slime.backends": backends,
        "slime.backends.megatron_utils": megatron_utils,
        "slime.backends.megatron_utils.actor": actor,
    }
    spec = importlib.util.spec_from_file_location(
        "test_force_log_probs_recompute_patch",
        _MODULE_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, actor


def test_patch_disables_reuse_branch() -> None:
    _, actor = _load_patch()

    assert actor.MegatronTrainRayActor().train_actor() is False


def test_patch_rejects_unknown_actor_source() -> None:
    module, _ = _load_patch()

    with pytest.raises(RuntimeError, match="expected exactly one"):
        module._rewrite_train_actor_source("def train_actor(self):\n    pass\n")
