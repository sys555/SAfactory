#!/usr/bin/env python3
"""Create an equivalent Qwen3.5/3.8-27B HF checkpoint with 8 K/V heads."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-kv-heads", type=int, default=8)
    return parser.parse_args()


def duplicate_heads(tensor: torch.Tensor, old_heads: int, new_heads: int) -> torch.Tensor:
    if new_heads % old_heads:
        raise ValueError(f"target K/V heads ({new_heads}) must be a multiple of source heads ({old_heads})")
    if tensor.shape[0] % old_heads:
        raise ValueError(f"tensor leading dimension {tensor.shape[0]} is not divisible by {old_heads}")
    head_dim = tensor.shape[0] // old_heads
    expanded = tensor.reshape(old_heads, head_dim, *tensor.shape[1:]).repeat_interleave(
        new_heads // old_heads, dim=0
    )
    return expanded.reshape(new_heads * head_dim, *tensor.shape[1:]).contiguous()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output:
        raise ValueError("source and output must differ")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")

    config = json.loads((source / "config.json").read_text())
    text_config = config.get("text_config", config)
    old_heads = int(text_config["num_key_value_heads"])
    attention_heads = int(text_config["num_attention_heads"])
    new_heads = args.target_kv_heads
    if attention_heads % new_heads:
        raise ValueError(f"attention heads ({attention_heads}) must be divisible by target K/V heads ({new_heads})")
    if old_heads == new_heads:
        raise ValueError(f"checkpoint already has {new_heads} K/V heads")

    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    transform_keys = {
        key
        for key in weight_map
        if key.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight"))
    }
    if not transform_keys:
        raise RuntimeError("no full-attention K/V projection tensors found")
    transform_shards = {weight_map[key] for key in transform_keys}

    output.mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name in {"config.json", "model.safetensors.index.json"} or entry.name in transform_shards:
            continue
        destination = output / entry.name
        os.symlink(entry.resolve(), destination, target_is_directory=entry.is_dir())

    added_bytes = 0
    for shard_name in sorted(transform_shards):
        shard_path = source / shard_name
        tensors = load_file(shard_path, device="cpu")
        metadata = None
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
        for key in sorted(set(tensors) & transform_keys):
            before = tensors[key]
            after = duplicate_heads(before, old_heads, new_heads)
            added_bytes += (after.numel() - before.numel()) * before.element_size()
            tensors[key] = after
        save_file(tensors, output / shard_name, metadata=metadata)
        print(f"rewrote {shard_name}", flush=True)

    text_config["num_key_value_heads"] = new_heads
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=True) + "\n")
    index.setdefault("metadata", {})["total_size"] = int(index.get("metadata", {}).get("total_size", 0)) + added_bytes
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2, ensure_ascii=True) + "\n")

    manifest = {
        "source": str(source),
        "source_num_key_value_heads": old_heads,
        "target_num_key_value_heads": new_heads,
        "num_attention_heads": attention_heads,
        "transformed_tensor_count": len(transform_keys),
        "added_tensor_bytes": added_bytes,
        "equivalence": "each source K/V head duplicated; Q heads regrouped without reordering",
    }
    (output / "qg8_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
