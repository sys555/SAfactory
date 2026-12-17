from __future__ import annotations

import os
import tempfile
from io import BytesIO

os.environ.setdefault("AIEVOBOX_ROOT", tempfile.mkdtemp(prefix="safactory-test-"))

from rl import buffer_server  # noqa: E402
from rl.buffer_server import launcher_runtime_args, wait_for_public_gateway  # noqa: E402


def test_sandbox_launcher_args_include_config_and_exact_capacity(monkeypatch) -> None:
    monkeypatch.setenv("AIEVOBOX_SANDBOX_CONFIG", "/tmp/config.sandbox.yaml")
    monkeypatch.setenv("AIEVOBOX_RJOB_CONFIG", "/tmp/config.rjob.yaml")
    monkeypatch.setenv("AIEVOBOX_POOL_MULTIPLIER", "1")
    monkeypatch.setenv("AIEVOBOX_MAX_WORKERS", "64")
    monkeypatch.setenv("AIEVOBOX_EPISODE_START_WAVE_SIZE", "4")
    monkeypatch.setenv("AIEVOBOX_EPISODE_START_WAVE_INTERVAL_S", "60")

    assert launcher_runtime_args("sandbox") == [
        "--sandbox-config",
        "/tmp/config.sandbox.yaml",
        "--multiplier",
        "1",
        "--max-workers",
        "64",
        "--episode-start-wave-size",
        "4",
        "--episode-start-wave-interval-s",
        "60",
    ]


def test_rjob_launcher_args_do_not_leak_sandbox_config(monkeypatch) -> None:
    monkeypatch.setenv("AIEVOBOX_SANDBOX_CONFIG", "/tmp/config.sandbox.yaml")
    monkeypatch.setenv("AIEVOBOX_RJOB_CONFIG", "/tmp/config.rjob.yaml")
    monkeypatch.delenv("AIEVOBOX_POOL_MULTIPLIER", raising=False)
    monkeypatch.delenv("AIEVOBOX_MAX_WORKERS", raising=False)
    monkeypatch.delenv("AIEVOBOX_EPISODE_START_WAVE_SIZE", raising=False)
    monkeypatch.delenv("AIEVOBOX_EPISODE_START_WAVE_INTERVAL_S", raising=False)

    assert launcher_runtime_args("rjob") == [
        "--rjob-config",
        "/tmp/config.rjob.yaml",
    ]


def test_public_gateway_wait_requires_matching_instance(monkeypatch) -> None:
    class Response:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = BytesIO(body)

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def read(self) -> bytes:
            return self._body.read()

    responses = iter(
        [
            Response(b'{"status":"ready","instance_id":"old-run"}'),
            Response(b'{"status":"ready","instance_id":"this-run"}'),
        ]
    )
    monkeypatch.setenv("AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S", "2")
    monkeypatch.setenv("AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S", "0.1")
    monkeypatch.setenv("SAFACTORY_GATEWAY_INSTANCE_ID", "this-run")
    monkeypatch.setattr(buffer_server, "urlopen", lambda *args, **kwargs: next(responses))

    wait_for_public_gateway("http://gateway.example/v1/sessions")


def test_public_gateway_wait_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S", raising=False)
    monkeypatch.delenv("SAFACTORY_GATEWAY_INSTANCE_ID", raising=False)
    monkeypatch.setattr(
        buffer_server,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected probe")),
    )

    wait_for_public_gateway("http://gateway.example/v1/sessions")
