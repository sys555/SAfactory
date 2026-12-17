import yaml
import pytest

from gateway.config import load_gateway_config


def test_route_api_key_can_come_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_GATEWAY_ROUTE_KEY", "secret-from-env")
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump({
        "llm_routes": {
            "model": {
                "base_url": "http://model.example/v1",
                "api_key": "${TEST_GATEWAY_ROUTE_KEY}",
            }
        }
    }))
    config = load_gateway_config(str(path))
    assert config.llm_routes["model"].api_key == "secret-from-env"


def test_missing_route_api_key_environment_variable_fails(monkeypatch, tmp_path):
    monkeypatch.delenv("MISSING_GATEWAY_ROUTE_KEY", raising=False)
    path = tmp_path / "gateway.yaml"
    path.write_text(yaml.safe_dump({
        "llm_routes": {
            "model": {
                "base_url": "http://model.example/v1",
                "api_key": "${MISSING_GATEWAY_ROUTE_KEY}",
            }
        }
    }))
    with pytest.raises(ValueError, match="MISSING_GATEWAY_ROUTE_KEY"):
        load_gateway_config(str(path))
