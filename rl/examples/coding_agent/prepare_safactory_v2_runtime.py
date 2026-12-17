#!/usr/bin/env python3
"""Render the per-run SAfactory v2 Sandbox connection config."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import yaml


def _parse_bool(value: str) -> bool:
    normalized = str(value or "").strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"expected a boolean, got {value!r}")


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def render_config(*, template: Path, gateway_base_url: str, output_dir: Path, startup_concurrency: int | None = None) -> Path:
    parsed = urlsplit(gateway_base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path.rstrip("/") != "/v1/sessions"
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Gateway URL must be an HTTP(S) /v1/sessions URL")
    if parsed.hostname.endswith((".svc", ".cluster.local")):
        raise ValueError("Sandbox Gateway must use a cross-cluster hostname")

    config = yaml.safe_load(template.read_text(encoding="utf-8")) or {}
    sandbox = config.get("sandbox")
    if not isinstance(sandbox, dict):
        raise ValueError("Sandbox template must define sandbox")
    sandbox["gateway_base_url"] = gateway_base_url.rstrip("/")
    concurrency = 8 if startup_concurrency is None else startup_concurrency
    if concurrency < 1:
        raise ValueError("Sandbox startup concurrency must be positive")
    sandbox["startup_concurrency"] = concurrency
    network = sandbox.setdefault("network", {})
    allowed = network.setdefault("allow", [])
    if parsed.hostname not in allowed:
        allowed.insert(0, parsed.hostname)

    output = output_dir / "config.safactory_v2.yaml"
    _atomic_write(output, yaml.safe_dump(config, sort_keys=False))
    return output


def render_agent_start(
    *,
    template: Path,
    output_dir: Path,
    docker_auths: str,
    registry_host_ip: str,
    image_cache_dir: str,
    image_cache_load_only: bool = False,
) -> Path:
    cache_path = PurePosixPath(image_cache_dir)
    if (
        not cache_path.is_absolute()
        or cache_path.parts[:3] != ("/", "sandbox-data", "results")
    ):
        raise ValueError(
            "Sandbox runtime image cache must be below /sandbox-data/results"
        )
    try:
        parsed_auths = json.loads(docker_auths)
    except json.JSONDecodeError as exc:
        raise ValueError("SAFACTORY_DOCKER_AUTHS must be valid JSON") from exc
    if not isinstance(parsed_auths, dict) or not parsed_auths:
        raise ValueError("SAFACTORY_DOCKER_AUTHS must contain a non-empty object")

    config = yaml.safe_load(template.read_text(encoding="utf-8")) or {}
    container = config.get("container")
    if not isinstance(container, dict):
        raise ValueError("Agent start template must define container")
    env = container.setdefault("env", {})
    if not isinstance(env, dict):
        raise ValueError("Agent start template container.env must be a mapping")
    env["SAFACTORY_DOCKER_AUTHS"] = docker_auths
    env["SAFACTORY_REGISTRY_HOST_IP"] = registry_host_ip
    env["SAFACTORY_RUNTIME_IMAGE_CACHE_DIR"] = image_cache_dir
    env["SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY"] = (
        "1" if image_cache_load_only else "0"
    )

    runner = container.get("runner_entrypoint")
    if isinstance(runner, dict) and runner.get("source"):
        source = Path(str(runner["source"]))
        if not source.is_absolute():
            runner["source"] = str((template.parent / source).resolve())
    sandbox = config.get("sandbox")
    if isinstance(sandbox, dict):
        for item in sandbox.get("embedded_files", []) or []:
            if not isinstance(item, dict) or not item.get("source"):
                continue
            source = Path(str(item["source"]))
            if not source.is_absolute():
                item["source"] = str((template.parent / source).resolve())

    output = output_dir / "coding_agent_start.sandbox.yaml"
    _atomic_write(output, yaml.safe_dump(config, sort_keys=False))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--gateway-base-url", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--startup-concurrency", type=int, default=8)
    parser.add_argument("--agent-start-template", type=Path)
    parser.add_argument(
        "--docker-auths",
        default=os.environ.get("SAFACTORY_DOCKER_AUTHS", ""),
    )
    parser.add_argument(
        "--registry-host-ip",
        default=os.environ.get("SAFACTORY_REGISTRY_HOST_IP", "10.102.254.2"),
    )
    parser.add_argument(
        "--image-cache-dir",
        default=os.environ.get(
            "SAFACTORY_RUNTIME_IMAGE_CACHE_DIR",
            "/sandbox-data/results/coding-agent/runtime-image-cache",
        ),
    )
    parser.add_argument(
        "--image-cache-load-only",
        default=os.environ.get("SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY", "0"),
    )
    args = parser.parse_args()
    output = render_config(
        template=args.template,
        gateway_base_url=args.gateway_base_url,
        output_dir=args.output_dir,
        startup_concurrency=args.startup_concurrency,
    )
    print(f"Sandbox config: {output}")
    if args.agent_start_template is not None:
        agent_start = render_agent_start(
            template=args.agent_start_template,
            output_dir=args.output_dir,
            docker_auths=args.docker_auths,
            registry_host_ip=args.registry_host_ip,
            image_cache_dir=args.image_cache_dir,
            image_cache_load_only=_parse_bool(args.image_cache_load_only),
        )
        print(f"Agent start config: {agent_start}")


if __name__ == "__main__":
    main()
