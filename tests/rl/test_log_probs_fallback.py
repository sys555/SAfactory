"""Regression tests for the narrow Slime None-log-prob compatibility fix."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch


_MODULE_PATH = Path(__file__).resolve().parents[2] / "rl/patches/log_probs_fallback.py"


def _load_patch(original_compute):
    slime = ModuleType("slime")
    slime_backends = ModuleType("slime.backends")
    slime_megatron = ModuleType("slime.backends.megatron_utils")
    slime_loss = ModuleType("slime.backends.megatron_utils.loss")
    slime_loss.compute_advantages_and_returns = original_compute

    megatron = ModuleType("megatron")
    megatron_core = ModuleType("megatron.core")
    mpu = ModuleType("megatron.core.mpu")
    mpu.get_context_parallel_world_size = lambda: 1
    megatron_core.mpu = mpu

    modules = {
        "slime": slime,
        "slime.backends": slime_backends,
        "slime.backends.megatron_utils": slime_megatron,
        "slime.backends.megatron_utils.loss": slime_loss,
        "megatron": megatron,
        "megatron.core": megatron_core,
        "megatron.core.mpu": mpu,
    }
    spec = importlib.util.spec_from_file_location("test_log_probs_fallback_patch", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return slime_loss.compute_advantages_and_returns


def test_temporary_log_probs_are_removed_before_policy_loss():
    def original_compute(_args, rollout_data):
        assert len(rollout_data["log_probs"]) == 2
        assert all(torch.count_nonzero(item) == 0 for item in rollout_data["log_probs"])
        rollout_data["advantages"] = [torch.ones(3), torch.ones(2)]

    compute = _load_patch(original_compute)
    args = type(
        "Args",
        (),
        {"kl_coef": 0, "use_rollout_logprobs": False, "use_critic": False},
    )()
    rollout_data = {
        "total_lengths": [5, 4],
        "response_lengths": [3, 2],
        "loss_masks": [torch.ones(3), torch.ones(2)],
    }

    compute(args, rollout_data)

    assert "log_probs" not in rollout_data
    assert "advantages" in rollout_data


def test_existing_log_probs_are_never_removed():
    existing = [torch.tensor([-0.5])]

    def original_compute(_args, rollout_data):
        assert rollout_data["log_probs"] is existing

    compute = _load_patch(original_compute)
    args = type(
        "Args",
        (),
        {"kl_coef": 0, "use_rollout_logprobs": False, "use_critic": False},
    )()
    rollout_data = {"log_probs": existing}

    compute(args, rollout_data)

    assert rollout_data["log_probs"] is existing
