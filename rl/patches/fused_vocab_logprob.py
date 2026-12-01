"""Skip the full-vocab logit tensor and compute log-probs in vocab chunks.

slime calls GPTModel with labels=None, so the output layer materializes
``[T, vocab/TP]`` fp32 logits before any log-prob chunking. On Qwen3.6 that
tensor is about 13 GB at 26k tokens, and the loss backward keeps extra copies.

When ``FUSED_VOCAB_LOGPROB=1``, the output projection is replaced by a
sequence-parallel gather of the hidden state. Log-probs are then
``log_softmax(hidden @ W_chunk)`` over vocab tiles, which matches
``compute_log_probs`` and never allocates ``[T, V]``.

Entropy is computed under ``no_grad``. This job sets entropy_coef=0, so the
entropy value is only a log metric. A non-zero entropy coefficient would not
get a gradient through this path.
"""
import os

import torch
import torch.distributed as dist

_ENABLED = os.environ.get("FUSED_VOCAB_LOGPROB", "0") == "1"
_CHUNK = int(os.environ.get("FUSED_VOCAB_CHUNK", "4096"))
_STATE = {}
_WARNED = False


class ChunkedVocabLogProb(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, temperature, chunk_size, tp_rank, tp_size, sequence_parallel, tp_group):
        # hidden [T, H], weight [V_local, H], labels [T] global token ids.
        temperature = float(temperature)
        chunk_size = int(chunk_size)
        tp_rank = int(tp_rank)
        tp_size = int(tp_size)
        vocab = weight.size(0)
        vocab_start = tp_rank * vocab
        local_labels = labels - vocab_start
        in_shard = (local_labels >= 0) & (local_labels < vocab)

        max_logit = hidden.new_full((hidden.size(0),), -float("inf"))
        sum_exp = hidden.new_zeros(hidden.size(0))
        target = hidden.new_zeros(hidden.size(0))

        for c0 in range(0, vocab, chunk_size):
            c1 = min(c0 + chunk_size, vocab)
            logits = hidden.matmul(weight[c0:c1].float().t())
            if temperature != 1.0:
                logits = logits / temperature
            cmax = logits.amax(dim=-1)
            new_max = torch.maximum(max_logit, cmax)
            sum_exp = sum_exp * torch.exp(max_logit - new_max) + torch.exp(logits - new_max.unsqueeze(-1)).sum(-1)
            max_logit = new_max
            local = local_labels - c0
            width = c1 - c0
            in_chunk = in_shard & (local >= 0) & (local < width)
            if in_chunk.any():
                picked = logits.gather(1, local.clamp(0, width - 1).unsqueeze(1)).squeeze(1)
                target = torch.where(in_chunk, picked, target)

        if tp_group is not None and tp_size > 1:
            global_max = max_logit.clone()
            dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
            sum_exp = sum_exp * torch.exp(max_logit - global_max)
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)
            dist.all_reduce(target, op=dist.ReduceOp.SUM, group=tp_group)
            max_logit = global_max

        lse = max_logit + torch.log(sum_exp.clamp_min(1e-20))
        logprob = (target - lse).unsqueeze(-1)

        ctx.save_for_backward(hidden, weight, labels, lse)
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        ctx.tp_rank = tp_rank
        ctx.tp_size = tp_size
        ctx.sequence_parallel = bool(sequence_parallel)
        ctx.tp_group = tp_group
        return logprob

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, labels, lse = ctx.saved_tensors
        temperature = ctx.temperature
        chunk_size = ctx.chunk_size
        vocab = weight.size(0)
        vocab_start = ctx.tp_rank * vocab
        local_labels = labels - vocab_start
        in_shard = (local_labels >= 0) & (local_labels < vocab)
        grad_tok = grad_output.squeeze(-1)

        d_hidden = torch.zeros_like(hidden)
        d_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32)
        for c0 in range(0, vocab, chunk_size):
            c1 = min(c0 + chunk_size, vocab)
            w_chunk = weight[c0:c1].float()
            logits = hidden.matmul(w_chunk.t())
            if temperature != 1.0:
                logits = logits / temperature
            probs = torch.exp(logits - lse.unsqueeze(-1))
            d_scaled = -probs * grad_tok.unsqueeze(-1)
            local = local_labels - c0
            width = c1 - c0
            in_chunk = in_shard & (local >= 0) & (local < width)
            if in_chunk.any():
                d_scaled[in_chunk, local[in_chunk]] += grad_tok[in_chunk]
            d_raw = d_scaled if temperature == 1.0 else d_scaled / temperature
            d_hidden = d_hidden + d_raw.matmul(w_chunk)
            d_weight[c0:c1] = d_raw.transpose(0, 1).matmul(hidden)

        if ctx.tp_group is not None and ctx.tp_size > 1 and not ctx.sequence_parallel:
            dist.all_reduce(d_hidden, op=dist.ReduceOp.SUM, group=ctx.tp_group)

        main_grad = getattr(weight, "main_grad", None)
        if main_grad is not None:
            main_grad.add_(d_weight.to(dtype=main_grad.dtype))
            d_weight_out = None
        elif weight.requires_grad:
            d_weight_out = d_weight.to(dtype=weight.dtype)
        else:
            d_weight_out = None
        return d_hidden, d_weight_out, None, None, None, None, None, None, None


def _entropy_nongrad(hidden, weight, labels, temperature, chunk_size, tp_rank, tp_size, tp_group):
    with torch.no_grad():
        vocab = weight.size(0)
        max_logit = hidden.new_full((hidden.size(0),), -float("inf"))
        sum_exp = hidden.new_zeros(hidden.size(0))
        for c0 in range(0, vocab, chunk_size):
            c1 = min(c0 + chunk_size, vocab)
            logits = hidden.matmul(weight[c0:c1].float().t())
            if temperature != 1.0:
                logits = logits / temperature
            cmax = logits.amax(dim=-1)
            new_max = torch.maximum(max_logit, cmax)
            sum_exp = sum_exp * torch.exp(max_logit - new_max) + torch.exp(logits - new_max.unsqueeze(-1)).sum(-1)
            max_logit = new_max
        if tp_group is not None and tp_size > 1:
            global_max = max_logit.clone()
            dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=tp_group)
            scale = torch.exp(max_logit - global_max)
            sum_exp = sum_exp * scale
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)
            max_logit = global_max
        # Second pass: p is exp(logit - lse), and lse is known.
        lse = max_logit + torch.log(sum_exp.clamp_min(1e-20))
        sum_p_logit = hidden.new_zeros(hidden.size(0))
        for c0 in range(0, vocab, chunk_size):
            c1 = min(c0 + chunk_size, vocab)
            logits = hidden.matmul(weight[c0:c1].float().t())
            if temperature != 1.0:
                logits = logits / temperature
            probs = torch.exp(logits - lse.unsqueeze(-1))
            sum_p_logit = sum_p_logit + (probs * logits).sum(-1)
        if tp_group is not None and tp_size > 1:
            dist.all_reduce(sum_p_logit, op=dist.ReduceOp.SUM, group=tp_group)
        return lse - sum_p_logit


def _install():
    if not _ENABLED:
        return
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
    from slime.backends.megatron_utils import loss as slime_loss

    orig_post = GPTModel._postprocess
    orig_get = slime_loss.get_log_probs_and_entropy

    def _postprocess(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs):
        output = getattr(self, "output_layer", None)
        vocab = getattr(output, "output_size", 0) if output is not None else 0
        inference = kwargs.get("inference_context") is not None or kwargs.get("inference_params") is not None
        if (
            labels is not None
            or not getattr(self, "post_process", False)
            or output is None
            or vocab < 10000
            or inference
        ):
            return orig_post(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)

        real_forward = output.forward

        def _hidden_forward(input_, weight=None, runtime_gather_output=None):
            w = output.weight if weight is None else weight
            hidden = input_
            if output.sequence_parallel:
                hidden = gather_from_sequence_parallel_region(
                    hidden, tensor_parallel_output_grad=True, group=output.tp_group
                )
            _STATE["weight"] = w
            _STATE["tp_group"] = output.tp_group
            _STATE["sequence_parallel"] = bool(output.sequence_parallel)
            _STATE["tp_rank"] = int(getattr(output, "tp_rank", 0) or 0)
            return hidden.float(), None

        # tp_rank lives on the parallel state, not the linear. Read it at loss time.
        output.forward = _hidden_forward
        try:
            return orig_post(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)
        finally:
            output.forward = real_forward

    def _get_log_probs_and_entropy(logits, *args, **kwargs):
        weight = _STATE.get("weight")
        if weight is None or logits.ndim != 3 or logits.size(-1) != weight.size(1):
            return orig_get(logits, *args, **kwargs)

        call_args = kwargs["args"]
        global _WARNED
        if getattr(call_args, "entropy_coef", 0) not in (0, 0.0) and not _WARNED:
            print(
                "[fused_vocab_logprob] entropy_coef != 0; entropy is logged without gradient",
                flush=True,
            )
            _WARNED = True

        saved_temp = call_args.rollout_temperature
        call_args.rollout_temperature = 1.0
        try:
            pairs = list(
                slime_loss.get_responses(
                    logits,
                    args=call_args,
                    unconcat_tokens=kwargs["unconcat_tokens"],
                    total_lengths=kwargs["total_lengths"],
                    response_lengths=kwargs["response_lengths"],
                    max_seq_lens=kwargs.get("max_seq_lens"),
                )
            )
        finally:
            call_args.rollout_temperature = saved_temp

        from megatron.core import mpu

        tp_group = _STATE.get("tp_group")
        tp_size = mpu.get_tensor_model_parallel_world_size()
        tp_rank = mpu.get_tensor_model_parallel_rank()
        log_probs_list = []
        entropy_list = []
        with_entropy = kwargs.get("with_entropy", False)
        for hidden_chunk, tokens_chunk in pairs:
            if hidden_chunk.size(0) == 0:
                log_probs_list.append(hidden_chunk.new_zeros((0, 1)))
                entropy_list.append(hidden_chunk.new_zeros((0,)) if with_entropy else None)
                continue
            log_prob = ChunkedVocabLogProb.apply(
                hidden_chunk,
                weight,
                tokens_chunk,
                float(saved_temp),
                _CHUNK,
                tp_rank,
                tp_size,
                _STATE.get("sequence_parallel", False),
                tp_group,
            )
            log_probs_list.append(log_prob)
            if with_entropy:
                entropy_list.append(
                    _entropy_nongrad(
                        hidden_chunk.detach(),
                        weight.detach(),
                        tokens_chunk,
                        float(saved_temp),
                        _CHUNK,
                        tp_rank,
                        tp_size,
                        tp_group,
                    )
                )
            else:
                entropy_list.append(None)

        res = {"log_probs": [lp.squeeze(-1) for lp in log_probs_list]}
        if with_entropy:
            res["entropy"] = entropy_list
        return torch.empty((0,), device=logits.device), res

    GPTModel._postprocess = _postprocess
    slime_loss.get_log_probs_and_entropy = _get_log_probs_and_entropy
    print(
        f"[fused_vocab_logprob] enabled, vocab chunk={_CHUNK}. "
        "Output layer returns hidden states; log-probs are computed in vocab tiles.",
        flush=True,
    )


try:
    _install()
except Exception as _exc:
    if _ENABLED:
        import sys

        print(f"[fused_vocab_logprob] WARNING: failed to install: {_exc}", file=sys.stderr)
