import asyncio

from clusters import sandbox_cluster
from clusters.sandbox_cluster import SandboxClusterBackend


class _Response:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return {"egress": [{"action": "allow", "target": "gateway.internal"}]}


class _AsyncClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, *, headers):
        return _Response()


def test_network_policy_verification_supports_python_310(monkeypatch):
    monkeypatch.delattr(asyncio, "timeout", raising=False)
    monkeypatch.setattr(sandbox_cluster.httpx, "AsyncClient", _AsyncClient)
    expected = {"egress": [{"action": "allow", "target": "gateway.internal"}]}

    asyncio.run(
        SandboxClusterBackend()._verify_network_policy(
            "sandbox-id",
            {
                "protocol": "http",
                "domain": "sandbox.invalid",
                "api_key": "redacted",
                "request_timeout_s": 1,
                "poll_interval_s": 0,
            },
            expected=expected,
            timeout_s=1,
        )
    )
