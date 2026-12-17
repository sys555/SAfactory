#!/usr/bin/env python3
"""Reshard a Megatron distcp checkpoint to a different parallel topology.

Usage (on the training machine, 8 GPUs):

    source /root/slime/scripts/models/qwen3.5-35B-A3B.sh
    PYTHONPATH=/root/slime:/root/Megatron-LM:$PYTHONPATH \
    torchrun --nproc_per_node=8 \
        rl/reshard_checkpoint.py \
        ${MODEL_ARGS[@]} \
        --hf-checkpoint /path/to/HF/model \
        --load /path/to/PP8_checkpoint \
        --save /path/to/new_checkpoint \
        --tensor-model-parallel-size 2 \
        --expert-model-parallel-size 4 \
        --pipeline-model-parallel-size 1 \
        --expert-tensor-parallel-size 1 \
        --context-parallel-size 1 \
        --use-distributed-optimizer \
        --bf16
"""
import sys
import os
import logging

_rank = os.getenv("RANK", "?")
print(f"[rank {_rank}] === reshard_checkpoint.py starting ===", flush=True)

try:
    import gc
    import shutil
    import traceback

    import torch
    import torch.distributed as dist
    from megatron.core.enums import ModelType
    from megatron.training.arguments import parse_args, validate_args
    from megatron.training.checkpointing import (
        get_checkpoint_name,
        get_checkpoint_tracker_filename,
        save_checkpoint,
        load_checkpoint as _megatron_load_checkpoint,
    )
    from megatron.training.training import get_model

    # --- slime imports (guard each one for old slime versions) ---
    from slime.backends.megatron_utils.arguments import set_default_megatron_args
    from slime.backends.megatron_utils.initialize import init
    from slime.backends.megatron_utils.model_provider import get_model_provider_func

    # slime.backends.megatron_utils.checkpoint may or may not exist;
    # we can fall back to raw Megatron load_checkpoint.
    try:
        from slime.backends.megatron_utils.checkpoint import load_checkpoint as _slime_load_checkpoint
        _HAVE_SLIME_CKPT = True
    except ImportError:
        _HAVE_SLIME_CKPT = False

    print(f"[rank {_rank}] === all imports successful (slime_ckpt={_HAVE_SLIME_CKPT}) ===", flush=True)
except Exception as e:
    print(f"[rank {_rank}] IMPORT ERROR: {e}", flush=True, file=sys.stderr)
    traceback.print_exc()
    raise


def add_reshard_args(parser):
    """Add reshard-specific arguments."""
    parser.add_argument("--hf-checkpoint", type=str, required=True,
                        help="HuggingFace model path (for tokenizer + config)")
    parser.add_argument("--megatron-to-hf-mode", choices=["raw", "bridge"], default="raw")
    parser.add_argument("--custom-model-provider-path", type=str, default=None)
    parser.add_argument("--allgather-cp", action="store_true", default=False)
    parser.add_argument("--model-role", choices=["actor", "critic"], default="actor")
    try:
        parser.add_argument("--padded-vocab-size", type=int, default=None)
    except Exception:
        pass
    return parser


def get_args():
    args = parse_args(add_reshard_args)
    args = set_default_megatron_args(args)

    # Set dummy values to pass validate_args
    args.save_interval = 1
    args.micro_batch_size = 1
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.global_batch_size = max(world_size, 1)

    # Critical: we're only loading model weights, not optimizer/RNG
    args.no_load_optim = True
    args.no_load_rng = True
    args.finetune = True

    validate_args(args)
    print(f"[rank {_rank}] === args parsed: TP={args.tensor_model_parallel_size} "
          f"EP={args.expert_model_parallel_size} PP={args.pipeline_model_parallel_size} "
          f"CP={args.context_parallel_size} ETP={args.expert_tensor_parallel_size}", flush=True)
    return args


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    # Initialize distributed environment (using standard PyTorch, not slime.utils.accelerator)
    world_size = int(os.getenv("WORLD_SIZE") or os.getenv("SLURM_NTASKS") or 1)
    local_rank = int(os.getenv("LOCAL_RANK") or os.getenv("SLURM_LOCALID") or 0)
    global_rank = int(os.getenv("RANK") or os.getenv("SLURM_PROCID") or 0)

    torch.cuda.set_device(local_rank)
    os.environ.setdefault("WORLD_SIZE", str(world_size))
    os.environ.setdefault("RANK", str(global_rank))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "12355")

    print(f"[rank {global_rank}] === initializing process group: world_size={world_size} ===", flush=True)
    dist.init_process_group(
        backend="nccl",
        world_size=world_size,
        rank=global_rank,
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    print(f"[rank {global_rank}] === process group initialized ===", flush=True)

    args = get_args()
    print(f"[rank {global_rank}] === initializing megatron ===", flush=True)
    init(args)
    print(f"[rank {global_rank}] === megatron initialized ===", flush=True)

    # Build model in the new topology
    print(f"[rank {global_rank}] === building model ===", flush=True)
    model = get_model(
        get_model_provider_func(args, role=args.model_role),
        ModelType.encoder_or_decoder,
        wrap_with_ddp=False,
    )
    print(f"[rank {global_rank}] === model built ===", flush=True)

    # Load from existing Megatron checkpoint
    print(f"[rank {global_rank}] >>> Loading checkpoint from: {args.load}", flush=True)
    print(f"[rank {global_rank}] >>> Topology: TP={args.tensor_model_parallel_size}, "
          f"EP={args.expert_model_parallel_size}, PP={args.pipeline_model_parallel_size}, "
          f"CP={args.context_parallel_size}, world_size={world_size}", flush=True)
    print(f"[rank {global_rank}] >>> This may take ~19 min for resharding...", flush=True)

    if _HAVE_SLIME_CKPT:
        iteration, _ = _slime_load_checkpoint(
            ddp_model=model,
            optimizer=None,
            opt_param_scheduler=None,
            checkpointing_context={},
            skip_load_to_model_and_opt=False,
        )
    else:
        # Fall back to raw Megatron load_checkpoint
        iteration, _ = _megatron_load_checkpoint(
            ddp_model=model,
            optimizer=None,
            opt_param_scheduler=None,
            checkpointing_context={},
            skip_load_to_model_and_opt=False,
        )
    print(f"[rank {global_rank}] >>> Checkpoint loaded at iteration {iteration}", flush=True)

    if torch.cuda.is_available():
        mem = torch.cuda.memory_allocated() / 1e9
        print(f"[rank {global_rank}] >>> After load: GPU mem = {mem:.2f} GB", flush=True)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

    # Save in the new topology
    print(f"[rank {global_rank}] >>> Saving checkpoint to: {args.save}", flush=True)
    save_checkpoint(1, model, None, None, 0)

    # Rename to 'release' format
    if dist.get_rank() == 0:
        tracker_filename = get_checkpoint_tracker_filename(args.save)
        with open(tracker_filename, "w") as f:
            f.write("release")
        source_dir = get_checkpoint_name(args.save, 1, False, return_base_dir=True)
        target_dir = get_checkpoint_name(args.save, -1, True, return_base_dir=True)
        if os.path.exists(source_dir):
            shutil.move(source_dir, target_dir)
        print(f">>> Done! New checkpoint at: {target_dir}", flush=True)
        print(f">>> Update LOAD_DIR and REF_LOAD_DIR to: {os.path.dirname(target_dir)}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[rank {_rank}] FATAL ERROR: {e}", flush=True, file=sys.stderr)
        traceback.print_exc()
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        raise
