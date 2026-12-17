"""Qwen3.5/3.6 model-spec adapter for H200 training.

The image's Qwen spec keeps Transformer Engine RMSNorm modules even when
``--transformer-impl local`` is selected. Its TE wheel has no runnable H200
RMSNorm kernel, so replace only norm modules and preserve the image's
attention and MoE implementations.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SequenceParallelRMSNorm(nn.Module):
    """Checkpoint-compatible RMSNorm using PyTorch's H200 kernel."""

    def __init__(self, config, hidden_size, eps=1e-5, **_kwargs):
        super().__init__()
        self.normalized_shape = (hidden_size,)
        self.eps = eps
        self.zero_centered_gamma = config.layernorm_zero_centered_gamma
        self.weight = nn.Parameter(torch.empty(hidden_size))
        nn.init.zeros_(self.weight) if self.zero_centered_gamma else nn.init.ones_(self.weight)
        self.weight.sequence_parallel = config.sequence_parallel

    def forward(self, hidden_states):
        weight = self.weight + 1 if self.zero_centered_gamma else self.weight
        return F.rms_norm(hidden_states, self.normalized_shape, weight, self.eps)


def _is_identity(value, identity_op) -> bool:
    return value is identity_op or getattr(value, "module", None) is identity_op


def patch_norms(block_spec, identity_op):
    """Replace norm constructors in a completed Qwen decoder block spec."""

    block_spec.layer_norm = SequenceParallelRMSNorm
    for layer_spec in block_spec.layer_specs:
        submodules = layer_spec.submodules
        if not _is_identity(submodules.input_layernorm, identity_op):
            submodules.input_layernorm = SequenceParallelRMSNorm
        submodules.pre_mlp_layernorm = SequenceParallelRMSNorm
        submodules.sharded_state_dict_keys_map.pop("pre_mlp_layernorm.", None)

        attention = getattr(submodules.self_attention, "submodules", None)
        if attention is None:
            continue
        for name in ("q_layernorm", "k_layernorm"):
            value = getattr(attention, name, None)
            if value is not None and not _is_identity(value, identity_op):
                setattr(attention, name, SequenceParallelRMSNorm)
    return block_spec


def get_qwen3_5_h200_spec(args, config, vp_stage):
    from megatron.core.transformer.identity_op import IdentityOp
    from slime_plugins.models.qwen3_5 import get_qwen3_5_spec

    return patch_norms(get_qwen3_5_spec(args, config, vp_stage), IdentityOp)
