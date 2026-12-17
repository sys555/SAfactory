from __future__ import annotations

import pytest

from clusters import sandbox_cluster
from clusters.sandbox_cluster import SandboxClusterBackend


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.headers = {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, str]:
        return {"id": "sandbox-id"}


class _Client:
    attempts = 0
    status_code = 201

    def __init__(self, **_kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def post(self, *_args, **_kwargs) -> _Response:
        type(self).attempts += 1
        return _Response(self.status_code)


@pytest.mark.parametrize("status_code", [429, 500])
def test_sandbox_create_failure_is_not_retried(monkeypatch, status_code) -> None:
    _Client.attempts = 0
    monkeypatch.setattr(_Client, "status_code", status_code)
    monkeypatch.setattr(sandbox_cluster.httpx, "Client", _Client)

    with pytest.raises(RuntimeError, match=f"HTTP {status_code}"):
        SandboxClusterBackend._post_sandbox(
            {"protocol": "http", "domain": "sandbox.invalid", "request_timeout_s": 1},
            {"image": {"uri": "example.invalid/image:latest"}},
        )

    assert _Client.attempts == 1


def test_sandbox_create_success_posts_once(monkeypatch) -> None:
    _Client.attempts = 0
    monkeypatch.setattr(_Client, "status_code", 201)
    monkeypatch.setattr(sandbox_cluster.httpx, "Client", _Client)

    created = SandboxClusterBackend._post_sandbox(
        {
            "protocol": "http",
            "domain": "sandbox.invalid",
            "api_key": "redacted",
            "request_timeout_s": 1,
        },
        {"image": {"uri": "example.invalid/image:latest"}},
    )

    assert created == {"id": "sandbox-id"}
    assert _Client.attempts == 1
