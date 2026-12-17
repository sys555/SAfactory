#!/usr/bin/env python3
"""Stage only model byte ranges from a trusted PyTorch DCP checkpoint.

This preserves the source tensor names and serialized chunks, without loading
the tensors or copying optimizer state. Useful when a conversion node lacks
the source filesystem mount. The source directory is never changed.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import pickle

from torch.distributed.checkpoint import TensorStorageMetadata

from rl.convert_patcheval_critic_qg8 import resolve_iteration_dir, split_projection_info, target_name


def stage(source: Path, output: Path):
    source = resolve_iteration_dir(source)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"staging output is not empty: {output}")
    # DCP metadata uses pickle; only use this with trusted training checkpoints.
    with (source / ".metadata").open("rb") as handle:
        metadata = pickle.load(handle)
    names = {name for name, item in metadata.state_dict_metadata.items()
             if isinstance(item, TensorStorageMetadata)
             and (target_name(name) is not None or split_projection_info(name) is not None)}
    if not names:
        raise RuntimeError("source contains no recognized model tensors")
    storage = {index: info for index, info in metadata.storage_data.items() if index.fqn in names}
    if {index.fqn for index in storage} != names:
        raise RuntimeError("model tensor storage entries are incomplete")
    total = sum(info.length for info in storage.values())
    iteration = output / "iter_0000000"
    iteration.mkdir(parents=True, exist_ok=True)
    files = sorted({info.relative_path for info in storage.values()})
    copied = 0
    for filename in files:
        path = Path(filename)
        if path.name != filename or path.is_absolute():
            raise ValueError(f"unexpected checkpoint storage path: {filename}")
        with (source / filename).open("rb") as src, (iteration / filename).open("xb") as dst:
            entries = sorted(((index, info) for index, info in storage.items()
                              if info.relative_path == filename), key=lambda pair: pair[1].offset)
            for index, info in entries:
                offset = dst.tell()
                src.seek(info.offset)
                remaining = info.length
                while remaining:
                    data = src.read(min(8 * 1024**2, remaining))
                    if not data:
                        raise EOFError(f"truncated source storage: {filename}, {index.fqn}")
                    dst.write(data)
                    remaining -= len(data)
                storage[index] = replace(info, offset=offset)
                copied += info.length
        print(f"staged {filename}: {copied / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)
    metadata.state_dict_metadata = {name: item for name, item in metadata.state_dict_metadata.items()
                                    if name in names}
    metadata.storage_data = storage
    if isinstance(metadata.planner_data, dict):
        metadata.planner_data = {name: item for name, item in metadata.planner_data.items() if name in names}
    with (iteration / ".metadata").open("xb") as handle:
        pickle.dump(metadata, handle)
    report = dict(source=str(source), tensor_count=len(names), bytes=copied,
                  optimizer_and_rng_dropped=True, serialized_model_chunks_unchanged=True)
    (output / "staging_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "latest_checkpointed_iteration.txt").write_text("0")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    stage(args.source, args.output)
