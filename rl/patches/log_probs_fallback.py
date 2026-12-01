"""Monkey-patch: fix NoneType crash in compute_advantages_and_returns.

slime v0.3.1's `can_reuse_log_probs_in_loss` optimization (actor.py ~line 427)
skips `compute_log_prob` when kl_coef==0, no rollout_logprobs, no critic,
etc. Then compute_advantages_and_returns (loss.py ~line 745) does:

    xs = log_probs or rollout_log_probs or values
    kl = [torch.zeros_like(x, ...) for x in xs]

and crashes with `TypeError: 'NoneType' object is not iterable` because
all three are None.

Fix: wrap compute_advantages_and_returns so that, when all three sources
are None (the can_reuse case) and kl_coef == 0, we temporarily provide
per-sample zero tensors while advantages are computed. The temporary field is
removed before policy loss so it cannot be mistaken for old-policy log-probs.

IMPORTANT: with Context Parallel (CP>1), log_probs must be shaped to the
CURRENT cp rank's response chunk (not the full response_length), otherwise
log_rollout_data's sum_of_sample_mean split fails with:
    RuntimeError: split_with_sizes expects split_sizes to sum exactly to X
We compute the per-rank chunk length via get_logits_and_tokens_offset_with_cp.
"""
import logging

import torch

logger = logging.getLogger(__name__)

try:
    from slime.backends.megatron_utils import loss as slime_loss
    from megatron.core import mpu

    _orig_compute_advantages_and_returns = slime_loss.compute_advantages_and_returns

    def _cp_chunk_length(total_length: int, response_length: int) -> int:
        """Response token count on the current CP rank for one sample."""
        cp_size = mpu.get_context_parallel_world_size()
        if cp_size <= 1:
            return response_length
        from slime.backends.megatron_utils.cp_utils import (
            get_logits_and_tokens_offset_with_cp,
        )
        _, _, _, tokens_offset = get_logits_and_tokens_offset_with_cp(
            total_length, response_length
        )
        # tokens_offset = (token_0, token_1), each (start, end) in full-seq coords
        return (tokens_offset[0][1] - tokens_offset[0][0]) + (
            tokens_offset[1][1] - tokens_offset[1][0]
        )

    def _patched_compute_advantages_and_returns(args, rollout_data):
        # Only intervene in the can_reuse_log_probs_in_loss scenario:
        # kl_coef == 0, no rollout logprobs, no critic, and all three
        # log_prob sources missing.
        inserted_log_probs = (
            getattr(args, "kl_coef", 0) == 0
            and not getattr(args, "use_rollout_logprobs", False)
            and not getattr(args, "use_critic", False)
            and rollout_data.get("log_probs") is None
            and rollout_data.get("rollout_log_probs") is None
            and rollout_data.get("values") is None
        )
        if inserted_log_probs:
            total_lengths = rollout_data.get("total_lengths") or []
            response_lengths = rollout_data.get("response_lengths") or []
            loss_masks = rollout_data.get("loss_masks")
            device = (
                loss_masks[0].device
                if loss_masks
                else torch.device("cuda")
            )
            # Shape log_probs to the current CP rank's response chunk so that
            # downstream sum_of_sample_mean (which splits by cp_chunk_lengths)
            # gets a matching tensor. For CP==1 this is just response_length.
            chunk_lengths = [
                _cp_chunk_length(tl, rl)
                for tl, rl in zip(total_lengths, response_lengths)
            ]
            rollout_data["log_probs"] = [
                torch.zeros(cl, dtype=torch.float32, device=device)
                for cl in chunk_lengths
            ]
        try:
            return _orig_compute_advantages_and_returns(args, rollout_data)
        finally:
            if inserted_log_probs:
                rollout_data.pop("log_probs", None)

    slime_loss.compute_advantages_and_returns = _patched_compute_advantages_and_returns
    logger.info("Patched compute_advantages_and_returns: NoneType fallback for can_reuse_log_probs_in_loss")
except Exception as _e:
    import sys
    print(f"[log_probs_fallback] WARNING: failed to patch: {_e}", file=sys.stderr)
