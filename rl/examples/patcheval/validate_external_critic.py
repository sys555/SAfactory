#!/usr/bin/env python3
"""Load a critic through Slime on TP4/PP2, or TP1/PP1 on an existing H200."""
from __future__ import annotations

import json
import inspect
import os
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core.enums import ModelType
from megatron.training.arguments import parse_args, validate_args
from megatron.training.training import get_model
from slime.backends.megatron_utils.arguments import set_default_megatron_args
from slime.backends.megatron_utils.checkpoint import load_checkpoint
from slime.backends.megatron_utils.initialize import init
from slime.backends.megatron_utils.model_provider import get_model_provider_func


def extra_args(parser):
    parser.add_argument("--hf-checkpoint", required=True)
    parser.add_argument("--megatron-to-hf-mode", default="raw")
    parser.add_argument("--custom-model-provider-path", default=None)
    parser.add_argument("--allgather-cp", action="store_true")
    return parser


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    try:
        args = set_default_megatron_args(parse_args(extra_args))
        args.micro_batch_size = args.global_batch_size = 1
        args.no_load_optim = args.no_load_rng = args.finetune = True
        validate_args(args)
        topology = (dist.get_world_size(), args.tensor_model_parallel_size,
                    args.pipeline_model_parallel_size, args.context_parallel_size)
        if topology not in {(8, 4, 2, 1), (1, 1, 1, 1)}:
            raise ValueError("use TP4/PP2 on eight GPUs or TP1/PP1 on an existing H200")
        init(args)
        model = get_model(get_model_provider_func(args, role="critic"),
                          ModelType.encoder_or_decoder, wrap_with_ddp=False)
        load_kwargs = dict(ddp_model=model, optimizer=None, opt_param_scheduler=None,
                           checkpointing_context={})
        if "skip_load_to_model_and_opt" in inspect.signature(load_checkpoint).parameters:
            load_kwargs["skip_load_to_model_and_opt"] = False
        iteration, _ = load_checkpoint(**load_kwargs)
        for chunk in model:
            for name, parameter in chunk.named_parameters():
                if not torch.isfinite(parameter).all().item():
                    raise RuntimeError(f"nonfinite critic parameter: {name}")
        torch.cuda.synchronize()
        dist.barrier()
        label = f"tp{args.tensor_model_parallel_size}pp{args.pipeline_model_parallel_size}"
        print(f"rank {dist.get_rank()}: {label} critic model load passed", flush=True)
        if dist.get_rank() == 0:
            proof = dict(world_size=dist.get_world_size(),
                         tensor_parallel=args.tensor_model_parallel_size,
                         pipeline_parallel=args.pipeline_model_parallel_size,
                         context_parallel=1, role="critic", iteration=iteration,
                         all_parameters_finite=True, backend="slime-megatron")
            filename = "model_load_validation.json" if topology == (8, 4, 2, 1) else f"model_load_validation.{label}.json"
            (Path(args.load) / filename).write_text(
                json.dumps(proof, indent=2) + "\n")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
