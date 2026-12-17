#!/usr/bin/env python3
"""Convert a PatchEval Qwen3.8-27B actor or critic to model-only DCP.

The source checkpoint was saved by an older Qwen3.5 model implementation.  In
addition to optimizer state, it contains split linear-attention projections.
This converter loads only model tensors, writes them with the current Slime
names. The default duplicates full-attention K/V heads for TP=8; use
--source-query-groups 4 --target-query-groups 4 to preserve the original
attention structure for TP=4/PP=2.

Run this inside the Slime training image, which provides PyTorch.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint import (
    FileSystemReader,
    TensorStorageMetadata,
    load_state_dict,
)


LINEAR_PARTS = {
    "query": "linear_attn.in_proj_qkv.weight",
    "key": "linear_attn.in_proj_qkv.weight",
    "value": "linear_attn.in_proj_qkv.weight",
}
CONV_PARTS = {
    "query": "linear_attn.conv1d.weight",
    "key": "linear_attn.conv1d.weight",
    "value": "linear_attn.conv1d.weight",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Checkpoint root or iteration directory")
    parser.add_argument("--output", type=Path, required=True, help="New checkpoint root")
    parser.add_argument("--num-attention-heads", type=int, default=24)
    parser.add_argument("--source-query-groups", type=int, default=4)
    parser.add_argument("--target-query-groups", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--expected-layers", type=int, default=64)
    parser.add_argument("--model-role", choices=["actor", "critic"], default="critic")
    parser.add_argument("--reference", type=Path, required=True,
                        help="Compatible BF16 Megatron actor checkpoint, used for the target schema and TE state")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--reuse-verified", action="store_true",
                        help="Reuse a matching completed native conversion after a full Megatron readback")
    return parser.parse_args()


@contextmanager
def checkpoint_process_group():
    """Megatron's native serializer requires a process group, even on CPU."""
    if torch.distributed.is_initialized():
        if torch.distributed.get_world_size() != 1:
            raise RuntimeError("conversion must run in a single process")
        yield
        return
    with tempfile.TemporaryDirectory(prefix="patcheval-critic-dcp-") as directory:
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{directory}/rendezvous", rank=0, world_size=1,
        )
        try:
            yield
        finally:
            torch.distributed.destroy_process_group()


def empty_bf16_te_state(value):
    # TE versions encode empty BF16 state either as None or an empty byte
    # tensor. Preserve that representation, never transplant FP8 scales.
    return value is None or (
        isinstance(value, torch.Tensor) and value.dtype == torch.uint8 and value.numel() == 0
    )


def reference_schema(reference_dir: Path):
    """Use the known-compatible model's exact storage keys and TE objects."""
    from megatron.core.dist_checkpointing.mapping import ShardedObject
    from megatron.core.dist_checkpointing.strategies.torch import TorchDistLoadShardedStrategy

    metadata = FileSystemReader(str(reference_dir)).read_metadata()
    model_prefixes = ("embedding.", "decoder.", "output_layer.")
    tensors = {key: item for key, item in metadata.state_dict_metadata.items()
               if key.startswith(model_prefixes) and isinstance(item, TensorStorageMetadata)}
    objects = {}
    for key, item in metadata.state_dict_metadata.items():
        # A reference may include RNG and optimizer state. Only model entries
        # define the target schema; training state is intentionally discarded.
        if not key.startswith(model_prefixes):
            continue
        if isinstance(item, TensorStorageMetadata):
            continue
        if "_extra_state/shard_" not in key:
            raise RuntimeError(f"unexpected non-tensor model entry in BF16 reference: {key}")
        objects[key] = ShardedObject.empty_from_unique_key(key)
    if not objects:
        raise RuntimeError("reference has no Transformer Engine extra-state schema")
    loaded = TorchDistLoadShardedStrategy().load(objects, reference_dir)
    # This converter is for BF16 models. Never substitute a reference model's
    # learned FP8 scales or fabricate serialized Transformer Engine state.
    for key, value in loaded.items():
        if not empty_bf16_te_state(value):
            raise RuntimeError(f"reference TE state is not empty BF16 state: {key}")
        objects[key].data = value
    return tensors, objects


def native_model_state(output, reference_tensors, reference_objects, *, query_group_ratio=1):
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    missing = set(reference_tensors) - set(output)
    # The actor LM head has no bias; Slime's scalar critic head does. Preserve
    # the trained bias rather than dropping it to match the actor schema.
    critic_bias = {"output_layer.bias"} if output["output_layer.weight"].shape[0] == 1 else set()
    unexpected = set(output) - set(reference_tensors) - critic_bias
    if missing or unexpected:
        raise RuntimeError(f"converted model schema mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for key, tensor in output.items():
        if key == "output_layer.bias" and key in critic_bias:
            if tuple(tensor.shape) != (1,):
                raise RuntimeError(f"unexpected critic bias shape: {tuple(tensor.shape)}")
            continue
        # Critic vocabulary padding and scalar value head differ from the actor.
        if key not in {"embedding.word_embeddings.weight", "output_layer.weight"}:
            expected_shape = tuple(reference_tensors[key].size)
            if key.endswith(".self_attention.linear_qkv.weight") and query_group_ratio != 1:
                # Q and output-gate rows stay fixed; only K/V groups expand.
                # The conversion function validates the precise fused layout.
                expected_shape = (tensor.shape[0], *expected_shape[1:])
            if tuple(tensor.shape) != expected_shape:
                raise RuntimeError(f"reference shape mismatch for {key}: {tuple(tensor.shape)}")
    model = {key: ShardedTensor.from_rank_offsets(key, tensor)
             for key, tensor in output.items()}
    model.update(reference_objects)
    return {"model": model, "checkpoint_version": 3.0, "iteration": 0,
            "num_floating_point_operations_so_far": 0}


def save_native_checkpoint(state, iteration_dir: Path):
    """Use Megatron's planner synchronously; its async writer requires CUDA."""
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.strategies.base import SaveShardedStrategy
    from megatron.core.dist_checkpointing.strategies.torch import (
        MCoreSavePlanner, _replace_state_dict_keys_with_sharded_keys, mcore_to_pyt_state_dict,
    )
    from torch.distributed.checkpoint import FileSystemWriter, save_state_dict

    class SynchronousMegatronSave(SaveShardedStrategy):
        def can_handle_sharded_objects(self):
            return True

        def save(self, sharded_state_dict, checkpoint_dir):
            sharded, _, _ = _replace_state_dict_keys_with_sharded_keys(sharded_state_dict)
            save_state_dict(
                mcore_to_pyt_state_dict(sharded, False),
                FileSystemWriter(str(checkpoint_dir)),
                planner=MCoreSavePlanner(flatten_state_dict=False, dedup_replicated_tensors=False),
            )

    dist_checkpointing.save(state, str(iteration_dir),
                            sharded_strategy=SynchronousMegatronSave("torch_dist", 1))


def verify_native_checkpoint(iteration_dir: Path, expected=None):
    """Exercise the real Megatron loader, including every TE ShardedObject."""
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor

    metadata = dist_checkpointing.load_tensors_metadata(str(iteration_dir))
    objects = dist_checkpointing.serialization.load_sharded_metadata(str(iteration_dir))
    state = {}
    for key, value in objects.items():
        if isinstance(value, ShardedObject):
            if "_extra_state" not in key:
                raise RuntimeError(f"unexpected checkpoint object: {key}")
            state[key] = value
        elif isinstance(value, ShardedTensor):
            if key.startswith("model."):
                raise RuntimeError(f"invalid model-prefixed storage key: {key}")
            state[key] = ShardedTensor.from_rank_offsets(
                key, torch.empty(value.global_shape, dtype=value.dtype, device="cpu"),
            )
    loaded = dist_checkpointing.load({"model": state}, str(iteration_dir), strict="raise_all")
    model = loaded["model"]
    if expected is not None:
        for key, tensor in expected.items():
            if not torch.equal(model[key], tensor):
                raise RuntimeError(f"Megatron round-trip changed tensor: {key}")
    for key, value in model.items():
        if "_extra_state" in key and not empty_bf16_te_state(value):
            raise RuntimeError(f"unexpected nonempty BF16 TE state: {key}")
    return {"backend": "megatron-native", "tensor_count": len(metadata),
            "extra_state_count": sum("_extra_state" in key for key in model),
            "all_tensors_equal": expected is not None}


def resolve_iteration_dir(source: Path) -> Path:
    source = source.resolve()
    if (source / ".metadata").is_file():
        return source
    tracker = source / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        raise FileNotFoundError(f"no .metadata or checkpoint tracker below {source}")
    value = tracker.read_text().strip()
    dirname = "release" if value == "release" else f"iter_{int(value):07d}"
    iteration_dir = source / dirname
    if not (iteration_dir / ".metadata").is_file():
        raise FileNotFoundError(f"checkpoint metadata is missing: {iteration_dir / '.metadata'}")
    return iteration_dir


def tensor_nbytes(metadata: TensorStorageMetadata) -> int:
    return int(torch.tensor(tuple(metadata.size)).prod().item()) * torch.empty(
        (), dtype=metadata.properties.dtype
    ).element_size()


def empty_from_metadata(metadata: TensorStorageMetadata) -> torch.Tensor:
    return torch.empty(tuple(metadata.size), dtype=metadata.properties.dtype, device="cpu")


def convert_fused_qkv_groups(
    tensor: torch.Tensor,
    *,
    num_attention_heads: int,
    source_query_groups: int,
    target_query_groups: int,
    head_dim: int,
) -> torch.Tensor:
    """Regroup fused gated-Q/K/V while preserving every query head's K/V."""
    if target_query_groups % source_query_groups:
        raise ValueError("target query groups must be a multiple of source query groups")
    if num_attention_heads % target_query_groups:
        raise ValueError("attention heads must be divisible by target query groups")
    source_q_per_group = num_attention_heads // source_query_groups
    target_q_per_group = num_attention_heads // target_query_groups
    group_ratio = target_query_groups // source_query_groups
    if source_q_per_group != target_q_per_group * group_ratio:
        raise ValueError("query group dimensions are inconsistent")

    expected_rows = source_query_groups * (2 * source_q_per_group + 2) * head_dim
    if tensor.ndim < 1 or tensor.shape[0] != expected_rows:
        raise ValueError(f"expected fused QKV leading dimension {expected_rows}, got {tuple(tensor.shape)}")

    trailing_shape = tuple(tensor.shape[1:])
    grouped = tensor.reshape(
        source_query_groups, 2 * source_q_per_group + 2, head_dim, *trailing_shape
    )
    queries = grouped[:, : 2 * source_q_per_group].reshape(
        source_query_groups, 2, source_q_per_group, head_dim, *trailing_shape
    )
    keys = grouped[:, 2 * source_q_per_group : 2 * source_q_per_group + 1]
    values = grouped[:, 2 * source_q_per_group + 1 :]

    new_groups = []
    for old_group in range(source_query_groups):
        for subgroup in range(group_ratio):
            start = subgroup * target_q_per_group
            stop = start + target_q_per_group
            query = queries[old_group, :, start:stop].reshape(
                2 * target_q_per_group, head_dim, *trailing_shape
            )
            new_groups.append(torch.cat((query, keys[old_group], values[old_group]), dim=0))
    return torch.stack(new_groups).reshape(-1, *trailing_shape).contiguous()


def target_name(source_name: str) -> str | None:
    if source_name.startswith(("embedding.", "output_layer.")):
        return source_name
    if source_name == "decoder.final_layernorm.weight":
        return source_name
    if not source_name.startswith("decoder.layers."):
        return None

    replacements = (
        (".self_attention.dt_bias", ".self_attention.linear_attn.dt_bias"),
        (".self_attention.A_log", ".self_attention.linear_attn.A_log"),
        # The old critic checkpoint stored this under ``in_proj`` while the
        # current Slime Qwen3.5 module nests it in ``linear_attn``.
        (".self_attention.in_proj.layer_norm_weight", ".self_attention.input_layernorm.weight"),
        (".self_attention.in_proj.weight.z", ".self_attention.linear_attn.in_proj_z.weight"),
        (".self_attention.in_proj.weight.beta", ".self_attention.linear_attn.in_proj_b.weight"),
        (".self_attention.in_proj.weight.alpha", ".self_attention.linear_attn.in_proj_a.weight"),
        (".self_attention.out_norm.weight", ".self_attention.linear_attn.norm.weight"),
        (".self_attention.out_proj.weight", ".self_attention.linear_attn.out_proj.weight"),
    )
    for old, new in replacements:
        if source_name.endswith(old):
            return source_name[: -len(old)] + new
    return source_name


def split_projection_info(source_name: str) -> tuple[str, str] | None:
    match = re.fullmatch(
        r"(decoder\.layers\.\d+\.self_attention)\.(in_proj|conv1d)\.weight\.(query|key|value)",
        source_name,
    )
    if not match:
        return None
    prefix, projection, part = match.groups()
    suffix = LINEAR_PARTS[part] if projection == "in_proj" else CONV_PARTS[part]
    return f"{prefix}.{suffix}", part


def prepare_state_dict(metadata: Any) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[str]]:
    tensor_metadata = {
        name: item
        for name, item in metadata.state_dict_metadata.items()
        if isinstance(item, TensorStorageMetadata)
    }
    model_metadata = {
        name: item
        for name, item in tensor_metadata.items()
        if target_name(name) is not None or split_projection_info(name) is not None
    }
    if not model_metadata:
        raise RuntimeError("no model tensors found in source checkpoint")

    output: dict[str, torch.Tensor] = {}
    load_map: dict[str, torch.Tensor] = {}
    fused_qkv_names: list[str] = []
    split_groups: dict[str, dict[str, tuple[str, TensorStorageMetadata]]] = {}

    for source_name, item in model_metadata.items():
        split_info = split_projection_info(source_name)
        if split_info:
            destination, part = split_info
            split_groups.setdefault(destination, {})[part] = (source_name, item)
            continue
        destination = target_name(source_name)
        assert destination is not None
        if source_name.endswith(".self_attention.linear_qkv.weight"):
            source_tensor = empty_from_metadata(item)
            load_map[source_name] = source_tensor
            fused_qkv_names.append(source_name)
            continue
        if destination in output:
            raise RuntimeError(f"duplicate target tensor: {destination}")
        output[destination] = empty_from_metadata(item)
        load_map[source_name] = output[destination]

    for destination, parts in split_groups.items():
        if set(parts) != {"query", "key", "value"}:
            raise RuntimeError(f"incomplete split projection for {destination}: {sorted(parts)}")
        ordered = [parts[name] for name in ("query", "key", "value")]
        shapes = [tuple(item.size) for _, item in ordered]
        if any(shape[1:] != shapes[0][1:] for shape in shapes[1:]):
            raise RuntimeError(f"split projection trailing shapes differ for {destination}: {shapes}")
        dtype = ordered[0][1].properties.dtype
        if any(item.properties.dtype != dtype for _, item in ordered[1:]):
            raise RuntimeError(f"split projection dtypes differ for {destination}")
        combined_shape = (sum(shape[0] for shape in shapes), *shapes[0][1:])
        combined = torch.empty(combined_shape, dtype=dtype, device="cpu")
        output[destination] = combined
        offset = 0
        for (source_name, _), shape in zip(ordered, shapes):
            load_map[source_name] = combined[offset : offset + shape[0]]
            offset += shape[0]

    return output, load_map, fused_qkv_names


def main() -> None:
    args = parse_args()
    with checkpoint_process_group():
        convert(args)


def original_source(iteration_dir: Path) -> Path:
    staging = iteration_dir.parent / "staging_manifest.json"
    if staging.is_file():
        return Path(json.loads(staging.read_text())["source"]).resolve()
    return iteration_dir.resolve()


def check_reusable_conversion(args, source_dir: Path, output_root: Path):
    manifest = json.loads((output_root / "model_conversion.json").read_text())
    expected = dict(format_version=2, model_role=args.model_role,
                    source_query_groups=args.source_query_groups,
                    target_query_groups=args.target_query_groups,
                    num_attention_heads=args.num_attention_heads, head_dim=args.head_dim)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"cannot reuse conversion: {key} does not match {value!r}")
    recorded_source = Path(manifest.get("original_source", manifest["source"]))
    if original_source(recorded_source) != original_source(source_dir):
        raise RuntimeError("cannot reuse conversion: source checkpoint differs")
    if Path(manifest["reference"]).resolve() != resolve_iteration_dir(args.reference):
        raise RuntimeError("cannot reuse conversion: reference checkpoint differs")
    validation = manifest.get("validation", {})
    if (validation.get("backend") != "megatron-native"
            or validation.get("all_tensors_equal") is not True
            or validation.get("extra_state_count", 0) <= 0):
        raise RuntimeError("cannot reuse conversion without native tensor equality validation")
    return manifest


def convert(args) -> None:
    source_dir = resolve_iteration_dir(args.source)
    output_root = args.output.resolve()
    if args.verify_only:
        print(json.dumps(verify_native_checkpoint(resolve_iteration_dir(output_root)), indent=2), flush=True)
        return
    if args.reuse_verified and output_root.exists() and any(output_root.iterdir()):
        manifest = check_reusable_conversion(args, source_dir, output_root)
        readback = verify_native_checkpoint(resolve_iteration_dir(output_root))
        print(json.dumps(dict(reused_checkpoint=str(output_root),
                              original_validation=manifest["validation"],
                              readback=readback), indent=2), flush=True)
        return
    reference_dir = resolve_iteration_dir(args.reference)
    reference_tensors, reference_objects = reference_schema(reference_dir)
    output_iteration = output_root / "iter_0000000"
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_root}")
    output_iteration.mkdir(parents=True, exist_ok=True)

    reader = FileSystemReader(str(source_dir))
    metadata = reader.read_metadata()
    output, load_map, fused_qkv_names = prepare_state_dict(metadata)
    layer_ids = {
        int(match.group(1))
        for name in output
        if (match := re.match(r"decoder\.layers\.(\d+)\.", name))
    }
    if layer_ids != set(range(args.expected_layers)):
        raise RuntimeError(f"expected layers 0..{args.expected_layers - 1}, found {sorted(layer_ids)}")
    if len(fused_qkv_names) != args.expected_layers // 4:
        raise RuntimeError(
            f"expected {args.expected_layers // 4} full-attention QKV tensors, found {len(fused_qkv_names)}"
        )
    output_shape = tuple(output["output_layer.weight"].shape)
    if args.model_role == "critic" and output_shape != (1, 5120):
        raise RuntimeError(f"unexpected critic head: {output_shape}")
    if args.model_role == "actor" and not (
        len(output_shape) == 2 and output_shape[0] > 1 and output_shape[1] == 5120
    ):
        raise RuntimeError(f"unexpected actor output layer: {output_shape}")

    source_bytes = sum(tensor_nbytes(metadata.state_dict_metadata[name]) for name in load_map)
    print(f"loading {len(load_map)} model tensors ({source_bytes / 2**30:.2f} GiB) from {source_dir}", flush=True)
    load_state_dict(load_map, storage_reader=reader, no_dist=True)

    for source_name in fused_qkv_names:
        source_tensor = load_map.pop(source_name)
        destination = target_name(source_name)
        assert destination is not None
        output[destination] = convert_fused_qkv_groups(
            source_tensor,
            num_attention_heads=args.num_attention_heads,
            source_query_groups=args.source_query_groups,
            target_query_groups=args.target_query_groups,
            head_dim=args.head_dim,
        )
    del load_map

    output_bytes = sum(tensor.numel() * tensor.element_size() for tensor in output.values())
    print(f"saving {len(output)} tensors ({output_bytes / 2**30:.2f} GiB) to {output_iteration}", flush=True)
    # The outer model entry is a logical state-dict path. Storage keys are
    # specified by ShardedTensor.key and MUST NOT acquire a "model." prefix.
    save_native_checkpoint(
        native_model_state(output, reference_tensors, reference_objects,
                           query_group_ratio=args.target_query_groups // args.source_query_groups),
        output_iteration,
    )
    validation = verify_native_checkpoint(output_iteration, output)
    manifest = {
        "source": str(source_dir),
        "original_source": str(original_source(source_dir)),
        "model_role": args.model_role,
        "source_query_groups": args.source_query_groups,
        "target_query_groups": args.target_query_groups,
        "num_attention_heads": args.num_attention_heads,
        "head_dim": args.head_dim,
        "tensor_count": len(output),
        "full_attention_qkv_tensor_count": len(fused_qkv_names),
        "model_bytes": output_bytes,
        "optimizer_and_rng_dropped": True,
        "output_layer_shape": list(output["output_layer.weight"].shape),
        "embedding_shape": list(output["embedding.word_embeddings.weight"].shape),
        "format_version": 2,
        "reference": str(reference_dir),
        "validation": validation,
    }
    (output_root / "model_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.target_query_groups == 8:
        # Preserve the manifest used by existing TP=8 preflights.
        (output_root / "qg8_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Publish the tracker only after the real loader and tensor equality pass.
    (output_root / "latest_checkpointed_iteration.txt").write_text("0")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
