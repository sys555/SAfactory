"""Prepare MiMo data and a pinned, self-contained Claude CLI for native Slime."""

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tarfile
import tempfile
import urllib.request

CC_VERSION = "2.1.319"
CC_INTEGRITY = "FO4Sd23BO1VCQPiJe5vG3bNnmV5+YiTau7o1lqK3Fr5VlE4TLdKiyYpwQRwEXO91kE2l12Ep2i7J19T8Md2oOQ=="
DEFAULT_ROOT = "/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/model/slime-coding-agent-35b"
DEFAULT_PARQUET = "/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/dataset/XiaomiMiMo/MiMo-V2.6-RL-oss/code.parquet"


def convert_dataset(source, output):
    import pyarrow.parquet as pq

    # Reuse only the validated dataset parser and test script generator. No
    # SAfactory runtime, buffer, Harbor runner or job scheduling is imported.
    repo = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "mimo_dataset_parser", repo / "env/coding_agent/task_materializer.py"
    )
    parser = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parser
    spec.loader.exec_module(parser)
    manifest = repo / "env/coding_agent/mimo-v2.6-rl-oss-target-all.txt"
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            for batch in pq.ParquetFile(source).iter_batches(columns=["prompt", "extra_info"]):
                for row in batch.to_pylist():
                    task = parser.parse_mimo_row(row, image_manifest_path=manifest)
                    if task.instance_id in seen:
                        raise ValueError(f"Duplicate task: {task.instance_id}")
                    seen.add(task.instance_id)
                    # This entire script is sent exclusively to the fresh
                    # verifier, after the agent's diff. It restores test files,
                    # applies the hidden test patch, and runs the official cmd.
                    eval_cmd = "bash -c " + shlex.quote(parser._evaluation_script(task))
                    record = {
                        "prompt": task.problem_statement,
                        "label": task.instance_id,
                        "metadata": {
                            "instance_id": task.instance_id,
                            "image": task.image,
                            "workdir": task.workdir,
                            "problem_statement": task.problem_statement,
                            "eval_cmd": eval_cmd,
                            "verifier_timeout_s": task.verifier_timeout_s,
                        },
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if not seen:
                raise ValueError("Empty MiMo dataset")
            f.flush()
            os.fsync(f.fileno())
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Prepared {len(seen)} MiMo tasks: {output}")


def prepare_cli(output):
    if output.exists():
        with tarfile.open(output) as archive:
            package = json.load(archive.extractfile("package/package.json"))
            if package.get("version") != CC_VERSION or package.get("bin") != {"claude": "claude"}:
                raise ValueError(f"Unexpected CLI bundle: {output}")
            if archive.getmember("package/claude").size < 1_000_000:
                raise ValueError("Invalid Claude executable")
        print(f"CLI bundle ready: {output}")
        return
    url = f"https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-{CC_VERSION}.tgz"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Download and package on the data disk, without executing npm install hooks.
    with tempfile.TemporaryFile(dir=output.parent) as downloaded:
        digest = hashlib.sha512()
        with urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                downloaded.write(chunk)
        if base64.b64encode(digest.digest()).decode() != CC_INTEGRITY:
            raise ValueError("Claude CLI SHA512 integrity mismatch")
        downloaded.seek(0)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
            temporary = Path(f.name)
        try:
            with tarfile.open(fileobj=downloaded, mode="r:gz") as src, tarfile.open(temporary, "w:gz") as dst:
                binaries = [m for m in src.getmembers() if m.isfile() and Path(m.name).name == "claude"]
                if len(binaries) != 1:
                    raise ValueError("Expected exactly one native Claude executable")
                binary = binaries[0]
                member = tarfile.TarInfo("package/claude")
                member.size, member.mode = binary.size, 0o755
                dst.addfile(member, src.extractfile(binary))
                package = json.dumps({
                    "name": "@anthropic-ai/claude-code-local-linux-x64",
                    "version": CC_VERSION,
                    "bin": {"claude": "claude"},
                    "os": ["linux"], "cpu": ["x64"], "license": "SEE LICENSE IN LICENSE.md",
                }).encode()
                member = tarfile.TarInfo("package/package.json")
                member.size, member.mode = len(package), 0o644
                dst.addfile(member, io.BytesIO(package))
                for license_file in src.getmembers():
                    if license_file.isfile() and "license" in Path(license_file.name).name.lower():
                        dst.addfile(license_file, src.extractfile(license_file))
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Prepared offline Claude Code {CC_VERSION}: {output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(DEFAULT_ROOT))
    cli.add_argument("--parquet", type=Path, default=Path(DEFAULT_PARQUET))
    cli.add_argument("--data-only", action="store_true")
    args = cli.parse_args()
    from slime_train_50step import check_data_path

    args.root = check_data_path(args.root)
    convert_dataset(args.parquet, args.root / "datasets/mimo-slime-v1.jsonl")
    if not args.data_only:
        prepare_cli(args.root / f"toolchain/claude-code-local-linux-x64-{CC_VERSION}.tgz")


if __name__ == "__main__":
    main()
