#!/usr/bin/env python3
"""Convert a PatchEval Qwen3.8-27B actor or critic to model-only qgroups=8 DCP.

The source checkpoint was saved by an older Qwen3.5 model implementation.  In
addition to optimizer state, it contains split linear-attention projections.
This converter loads only model tensors, writes them with the current Slime
names, and duplicates full-attention K/V heads so the result can load at TP=8.

Run this inside the Slime training image, which provides PyTorch.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint import (
    FileSystemReader,
    FileSystemWriter,
    TensorStorageMetadata,
    load_state_dict,
    save_state_dict,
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
    return parser.parse_args()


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
    source_dir = resolve_iteration_dir(args.source)
    output_root = args.output.resolve()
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
    save_state_dict(output, storage_writer=FileSystemWriter(str(output_iteration)), no_dist=True)

    (output_root / "latest_checkpointed_iteration.txt").write_text("0")
    (output_iteration / "metadata.json").write_text(
        json.dumps(
            {
                "sharded_backend": "torch_dist",
                "sharded_backend_version": 1,
                "common_backend": "torch",
                "common_backend_version": 1,
            }
        )
        + "\n"
    )
    manifest = {
        "source": str(source_dir),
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
    }
    (output_root / "qg8_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
