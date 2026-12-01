#!/usr/bin/env python3
"""Populate a local PatchEval image cache for later transfer to Sandbox AFS."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tmax"))
from image_archive_loader import _cache_entry_ready, _ensure_cached_image, _prepare_shared_cache_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    cache = args.cache_dir.resolve()
    images = sorted({json.loads(path.read_text())["sandbox_image"]
                     for path in args.datasets_dir.glob("*.jsonl")})
    if not images:
        raise SystemExit("No generated sandbox datasets found")
    if not args.check_only:
        _prepare_shared_cache_dir(cache, timeout_s=30)
    missing = []
    for image in images:
        key = hashlib.sha256(image.encode()).hexdigest()
        archive, metadata = cache / f"{key}.tar", cache / f"{key}.json"
        if _cache_entry_ready(archive, metadata, image=image):
            continue
        if args.check_only:
            missing.append(image)
            continue
        if archive.exists() or metadata.exists():
            raise SystemExit(f"Incomplete cache entry exists; inspect it manually: {image}")
        _ensure_cached_image(image, cache_dir=cache, env=os.environ, session_id="patcheval-prep",
                             pull_retries=3, wait_timeout_s=1800, load_only=False)
    print(f"images={len(images)} missing={len(missing)}")
    for image in missing:
        print(image)
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
