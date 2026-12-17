#!/usr/bin/env python3
"""Build nested-Docker registry auth from the SAfactory RJob config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


DEFAULT_REGISTRY = "registry-v2.h.pjlab.org.cn"


def load_registry_auth(config_path: Path, registry: str = DEFAULT_REGISTRY) -> str:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    rjob = config.get("rjob")
    if not isinstance(rjob, dict):
        raise ValueError(f"SAfactory config has no rjob mapping: {config_path}")
    username = str(rjob.get("access_key") or "").strip()
    password = str(rjob.get("secret_key") or "")
    if not username or not password:
        raise ValueError(
            f"rjob.access_key/secret_key are empty in {config_path}; "
            "cannot build registry auth"
        )
    registry = str(registry or "").strip()
    if not registry or "://" in registry or "/" in registry:
        raise ValueError(f"registry must be a hostname, got {registry!r}")
    return json.dumps(
        {registry: {"username": username, "password": password}},
        separators=(",", ":"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    args = parser.parse_args()
    print(load_registry_auth(args.config, args.registry))


if __name__ == "__main__":
    main()
