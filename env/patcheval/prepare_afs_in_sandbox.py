#!/usr/bin/env python3
"""Populate PatchEval's AFS cache from a dedicated, temporary Sandbox."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shlex
from pathlib import Path

from clusters.sandbox_cluster import SandboxClusterBackend, run_sandbox_command
from manager.simulation_config import load_agent_start_config, load_sandbox_global_config
from rl.examples.coding_agent.registry_auth import load_registry_auth

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "rl/examples/patcheval/generated_pi_sandbox_exp1_js77"
IMAGE = "registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches:safactory-harbor-runtime-v0.23.0"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    datasets = GENERATED / "datasets"
    images = sorted({json.loads(p.read_text())["sandbox_image"] for p in datasets.glob("*.jsonl")})
    if args.offset < 0 or args.limit < 0:
        raise ValueError("offset and limit must be non-negative")
    images = images[args.offset:]
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise RuntimeError("No images found")
    cfg = load_sandbox_global_config(str(ROOT / "rl/examples/coding_agent/config.safactory_v2.yaml"))
    cfg["network"]["allow"].append("registry.h.pjlab.org.cn")
    starts = load_agent_start_config(str(GENERATED / "patcheval_start.sandbox.yaml"))
    backend = SandboxClusterBackend(cluster_cfg={"job_id": "patcheval-afs-prepare", "sandbox": cfg, "env_types": starts})
    sandbox_id = ""
    sandbox = None
    try:
        sandbox_id, sandbox = await backend._create_sandbox(
            image=IMAGE, cfg=backend._config_for_env("patcheval_cve_2021_21384")
        )
        print(f"Dedicated Sandbox: {sandbox_id}; images: {len(images)}", flush=True)
        await sandbox.files.write_file("/tmp/image_archive_loader.py", (ROOT / "env/tmax/image_archive_loader.py").read_bytes(), mode=644)
        credentials = json.loads(load_registry_auth(ROOT / "config.yaml", "registry.h.pjlab.org.cn"))
        auths = {host: {"auth": base64.b64encode(f"{v['username']}:{v['password']}".encode()).decode()} for host, v in credentials.items()}
        await sandbox.files.write_file("/tmp/patcheval-registry-auth.json", json.dumps({"auths": auths}).encode(), mode=600)
        startup = """set -eu
mkdir -p /root/.docker /sandbox-data/results/patcheval-image-cache
cp /tmp/patcheval-registry-auth.json /root/.docker/config.json
dockerd --host=unix:///var/run/docker.sock --data-root=/tmp/patcheval-docker --storage-driver=vfs --max-concurrent-downloads=1 >/tmp/patcheval-dockerd.log 2>&1 &
for i in $(seq 1 120); do docker info >/dev/null 2>&1 && exit 0; sleep 1; done
tail -60 /tmp/patcheval-dockerd.log; exit 1
"""
        await sandbox.files.write_file("/tmp/patcheval-docker-start.sh", startup.encode(), mode=700)
        result = await run_sandbox_command(sandbox, "bash /tmp/patcheval-docker-start.sh", timeout_s=180)
        if result.exit_code:
            raise RuntimeError(f"dockerd startup failed: {result.stderr or result.stdout}")
        worker = '''import hashlib, os, sys
from pathlib import Path
from image_archive_loader import _cache_entry_ready, _ensure_cached_image, _prepare_shared_cache_dir
image = sys.argv[1]
cache = Path("/sandbox-data/results/patcheval-image-cache")
_prepare_shared_cache_dir(cache, timeout_s=30)
key = hashlib.sha256(image.encode()).hexdigest()
archive, metadata = cache / (key + ".tar"), cache / (key + ".json")
if _cache_entry_ready(archive, metadata, image=image):
    print("already cached", archive.stat().st_size, flush=True)
elif archive.exists() or metadata.exists():
    raise RuntimeError("incomplete entry exists; inspect manually")
else:
    result = _ensure_cached_image(image, cache_dir=cache, env=os.environ, session_id="patcheval-afs-prepare", pull_retries=3, wait_timeout_s=1800, load_only=False)
    print("cached", result.archive.stat().st_size, flush=True)
'''
        await sandbox.files.write_file("/tmp/patcheval-cache-image.py", worker.encode(), mode=644)
        for index, image in enumerate(images, 1):
            print(f"[{index}/{len(images)}] {image}", flush=True)
            command = f"PYTHONPATH=/tmp /opt/harbor-env/bin/python /tmp/patcheval-cache-image.py {shlex.quote(image)}"
            result = await run_sandbox_command(sandbox, command, timeout_s=2400)
            print(result.stdout, result.stderr, flush=True)
            if result.exit_code:
                raise RuntimeError(f"Image preparation failed: {image}")
            # The daemon is private to this dedicated Sandbox, so removing this
            # tag only releases its temporary layers, never a shared daemon's.
            await run_sandbox_command(sandbox, f"docker image rm {shlex.quote(image)} >/dev/null 2>&1 || true", timeout_s=180)
    finally:
        if sandbox_id:
            await backend._terminate(sandbox_id, sandbox)
        await backend.close()


if __name__ == "__main__":
    asyncio.run(main())
