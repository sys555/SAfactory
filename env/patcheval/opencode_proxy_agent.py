#!/usr/bin/env python3
"""OpenCode proxy agent for SAfactory PatchEval.

This module follows the same pattern as claude_code_proxy_agent.py in
SaFactory_0911/env/livecvebench: it injects the per-task SAfactory gateway
session URL into the OpenCode configuration so that every LLM request is
routed through the gateway for trajectory persistence.

When used with Terminal Bench (tb run --agent-import-path), the class
extends the upstream OpenCodeAgent and overrides _env / _install_agent_script.
When used standalone (without Terminal Bench), the helper functions
build_opencode_config() and resolve_gateway_url() can be called directly.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

# ---------------------------------------------------------------------------
# Standalone helpers (usable without Terminal Bench)
# ---------------------------------------------------------------------------

_PROVIDER_ID = "safactory"


def resolve_gateway_url() -> str:
    """Return the per-task gateway session URL from SAfactory env vars.

    Mirrors claude_code_proxy_agent._env: prefer the container-reachable
    URL, fall back to the host URL, and rewrite the hostname when a nested
    gateway host is provided.
    """
    gateway_session_url = (
        os.environ.get("SAFACTORY_GATEWAY_SESSION_URL_CONTAINER")
        or os.environ.get("SAFACTORY_GATEWAY_SESSION_URL")
        or os.environ.get("SAFACTORY_GATEWAY_BASE_URL")
        or os.environ.get("PATCHEVAL_OPENCODE_GATEWAY_BASE_URL")
    )
    if not gateway_session_url:
        raise RuntimeError(
            "No gateway URL found in SAFACTORY_GATEWAY_SESSION_URL_CONTAINER / "
            "SAFACTORY_GATEWAY_SESSION_URL / SAFACTORY_GATEWAY_BASE_URL / "
            "PATCHEVAL_OPENCODE_GATEWAY_BASE_URL"
        )
    gateway_session_url = gateway_session_url.rstrip("/")

    nested_gateway_host = os.environ.get("SAFACTORY_NESTED_GATEWAY_HOST")
    if nested_gateway_host:
        parts = urlsplit(gateway_session_url)
        netloc = nested_gateway_host
        if parts.port is not None:
            netloc = f"{nested_gateway_host}:{parts.port}"
        gateway_session_url = urlunsplit(
            (parts.scheme, netloc, parts.path, parts.query, parts.fragment)
        )

    return gateway_session_url


def build_opencode_config(
    *,
    gateway_session_url: str,
    route_model: str,
    context_limit: int = 131072,
    output_limit: int = 32768,
) -> dict:
    """Build an opencode config dict matching the SaFactory_0911 format.

    Key differences from the previous config-file approach:
    - Top-level ``model`` field so opencode knows the default model.
    - ``limit`` field on the model entry so opencode knows context/output
      bounds (without this, opencode may fail to parse streaming responses
      or use an overly small default output cap).
    - No ``apiKey`` in provider options (the gateway does not require it).
    """
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"{_PROVIDER_ID}/{route_model}",
        "provider": {
            _PROVIDER_ID: {
                "npm": "@ai-sdk/openai-compatible",
                "name": "SAfactory Gateway",
                "options": {"baseURL": gateway_session_url},
                "models": {
                    route_model: {
                        "name": route_model,
                        "limit": {
                            "context": context_limit,
                            "output": output_limit,
                        },
                    }
                },
            }
        },
    }


def build_opencode_config_content(
    *,
    gateway_session_url: str | None = None,
    route_model: str | None = None,
    context_limit: int = 131072,
    output_limit: int = 32768,
) -> str:
    """Return the OPENCODE_CONFIG_CONTENT JSON string.

    If gateway_session_url or route_model are not provided, they are read
    from environment variables (resolve_gateway_url / PATCHEVAL_OPENCODE_MODEL).
    """
    if gateway_session_url is None:
        gateway_session_url = resolve_gateway_url()
    if route_model is None:
        route_model = os.environ.get("PATCHEVAL_OPENCODE_MODEL")
        if not route_model:
            raise RuntimeError("PATCHEVAL_OPENCODE_MODEL is required")
    config = build_opencode_config(
        gateway_session_url=gateway_session_url,
        route_model=route_model,
        context_limit=context_limit,
        output_limit=output_limit,
    )
    return json.dumps(config, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Terminal Bench proxy agent (used when running via tb run)
# ---------------------------------------------------------------------------

# Try to import the upstream OpenCodeAgent. If Terminal Bench is not
# installed, the standalone helpers above are still usable.
try:
    from terminal_bench.agents.installed_agents.opencode.opencode_agent import (
        OpenCodeAgent as _BaseOpenCodeAgent,
    )

    class OpenCodeProxyAgent(_BaseOpenCodeAgent):
        """OpenCode agent that routes through the SAfactory gateway.

        Mirrors claude_code_proxy_agent.ClaudeCodeProxyAgent: override _env
        to inject OPENCODE_CONFIG_CONTENT with the per-task gateway session
        URL, and override _install_agent_script for offline installation.
        """

        @staticmethod
        def name() -> str:
            return "opencode-proxy"

        @property
        def _install_agent_script_path(self) -> Path:
            # Offline install: copy a pre-downloaded binary if available,
            # otherwise fall back to the upstream installer.
            override = os.environ.get("PATCHEVAL_OPENCODE_BIN", "").strip()
            if override and Path(override).is_file():
                script = f"""#!/bin/sh
set -eu
test -x {override}
install -m 755 {override} /usr/local/bin/opencode
opencode --version
"""
            else:
                script = """#!/bin/sh
set -eu
if command -v opencode >/dev/null 2>&1; then exit 0; fi
if command -v npm >/dev/null 2>&1; then npm install -g opencode-ai; fi
opencode --version
"""
            temp_file = tempfile.NamedTemporaryFile(
                mode="w", suffix=".sh", delete=False
            )
            try:
                temp_file.write(script)
            finally:
                temp_file.close()
            os.chmod(temp_file.name, 0o755)
            return Path(temp_file.name)

        @property
        def _env(self) -> dict[str, str]:
            env = dict(super()._env)
            # Pass through proxy settings
            for key in (
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "NO_PROXY",
                "http_proxy",
                "https_proxy",
                "no_proxy",
            ):
                value = os.environ.get(key)
                if value:
                    env[key] = value

            route_model = (
                os.environ.get("PATCHEVAL_OPENCODE_MODEL")
                or os.environ.get("SAFACTORY_ROUTE_MODEL")
                or "model"
            )
            gateway_session_url = resolve_gateway_url()
            config_content = build_opencode_config_content(
                gateway_session_url=gateway_session_url,
                route_model=route_model,
            )
            env["OPENCODE_CONFIG_CONTENT"] = config_content
            return env

except ImportError:
    # Terminal Bench is not installed; the standalone helpers are enough.
    pass
