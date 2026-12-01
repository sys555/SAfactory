from __future__ import annotations

from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.config import GatewayConfig


class _Storage:
    async def record_telemetry_batch(self, batch) -> None:
        del batch

    async def close(self) -> None:
        return None


def test_readyz_exposes_optional_gateway_instance_id(monkeypatch) -> None:
    monkeypatch.setenv("SAFACTORY_GATEWAY_INSTANCE_ID", "training-run-123")
    config = GatewayConfig(
        storage_type="sqlite",
        storage_config={"db_url": "sqlite://unused.db"},
        request_log_enabled=False,
    )

    with TestClient(create_app(config, storage=_Storage())) as client:
        response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json()["instance_id"] == "training-run-123"
