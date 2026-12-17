from __future__ import annotations

import pytest

from rl import gateway_autostart


def _base_env(monkeypatch):
    for name in (
        "RL_OPPONENT_MODEL",
        "RL_OPPONENT_BASE_URL",
        "RL_OPPONENT_API_KEY",
        "RL_OPPONENT_MAX_CONCURRENCY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RL_MODEL", "qwen36-learner")
    monkeypatch.setenv("LLM_PROXY_HOST", "127.0.0.1")
    monkeypatch.setenv("LLM_PROXY_PORT", "18890")
    monkeypatch.setenv("AIEVOBOX_POOL_SIZE", "2")


def test_gateway_config_keeps_single_learner_route_by_default(monkeypatch, tmp_path):
    _base_env(monkeypatch)
    config = gateway_autostart.build_gateway_config(aievobox_root=str(tmp_path))
    assert set(config["llm_routes"]) == {"qwen36-learner"}
    assert config["llm_routes"]["qwen36-learner"]["base_url"] == (
        "http://127.0.0.1:18890/v1"
    )


def test_gateway_config_adds_sessionless_frozen_opponent_route(monkeypatch, tmp_path):
    _base_env(monkeypatch)
    monkeypatch.setenv("RL_OPPONENT_MODEL", "qwen36-opponent-base")
    monkeypatch.setenv("RL_OPPONENT_BASE_URL", "http://10.0.0.8:30000/v1/")
    monkeypatch.setenv("RL_OPPONENT_API_KEY", "test-secret")
    monkeypatch.setenv("RL_OPPONENT_MAX_CONCURRENCY", "1")

    config = gateway_autostart.build_gateway_config(aievobox_root=str(tmp_path))

    assert set(config["llm_routes"]) == {
        "qwen36-learner",
        "qwen36-opponent-base",
    }
    opponent = config["llm_routes"]["qwen36-opponent-base"]
    assert opponent == {
        "base_url": "http://10.0.0.8:30000/v1",
        "api_key": "test-secret",
        "supports_stream": True,
        "max_concurrency": 1,
    }


def test_gateway_config_requires_distinct_valid_opponent_route(monkeypatch, tmp_path):
    _base_env(monkeypatch)
    monkeypatch.setenv("RL_OPPONENT_MODEL", "qwen36-learner")
    monkeypatch.setenv("RL_OPPONENT_BASE_URL", "http://10.0.0.8:30000/v1")
    with pytest.raises(ValueError, match="must differ"):
        gateway_autostart.build_gateway_config(aievobox_root=str(tmp_path))

    monkeypatch.setenv("RL_OPPONENT_MODEL", "qwen36-opponent-base")
    monkeypatch.setenv("RL_OPPONENT_BASE_URL", "10.0.0.8:30000/v1")
    with pytest.raises(ValueError, match="absolute http"):
        gateway_autostart.build_gateway_config(aievobox_root=str(tmp_path))


def test_explicit_database_overrides_training_database(monkeypatch, tmp_path):
    _base_env(monkeypatch)
    monkeypatch.setenv("AIEVOBOX_DB_URL", "sqlite:///training.db")
    config = gateway_autostart.build_gateway_config(
        aievobox_root=str(tmp_path), db_url="sqlite:///validation.db"
    )
    assert config["storage_config"]["db_url"] == "sqlite:///validation.db"
