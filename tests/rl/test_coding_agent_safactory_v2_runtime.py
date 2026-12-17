from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from manager.manager import AgentPoolManager, derive_sandbox_startup_concurrency
from manager.simulation_config import (
    _normalize_sandbox_config, load_agent_start_config, load_sandbox_global_config,
)
from rl.examples.coding_agent.prepare_safactory_v2_runtime import (
    render_agent_start,
    render_config,
)
from rl.examples.coding_agent.registry_auth import load_registry_auth


REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "rl" / "examples" / "coding_agent"


def test_render_config_binds_the_dedicated_gateway(tmp_path: Path) -> None:
    gateway = "http://coding-agent.example.org/v1/sessions"
    output = render_config(
        template=EXAMPLE / "config.safactory_v2.yaml",
        gateway_base_url=gateway,
        output_dir=tmp_path,
    )
    config = yaml.safe_load(output.read_text(encoding="utf-8"))["sandbox"]
    assert config["gateway_base_url"] == gateway
    assert config["network"]["allow"][0] == "coding-agent.example.org"


def test_coding_agent_sandbox_resources_and_runner_contract() -> None:
    starts = load_agent_start_config(str(EXAMPLE / "coding_agent_start.sandbox.yaml"))
    sandbox = starts["coding_agent"]["sandbox"]

    assert sandbox["resource"] == {"cpu": "3", "memory": "7Gi"}
    assert sandbox["extensions"]["runtimeClassName"] == "sysbox-runc"
    assert sandbox["extensions"]["fuse"] == "true"
    assert sandbox["run_command"] == "/opt/harbor-env/bin/python /work/safactory/runner.py"
    embedded_targets = {item["target"] for item in sandbox["embedded_files"]}
    assert {
        "/work/safactory/runner.py",
        "/work/safactory/coding_agent_codex.py",
        "/work/safactory/task_materializer.py",
        "/work/safactory/harbor_runner.py",
    }.issubset(embedded_targets)
    assert sandbox["env"]["SAFACTORY_DOCKER_MODE"] == "sandbox"
    assert sandbox["env"]["SAFACTORY_DOCKER_STORAGE_DRIVER"] == "vfs"
    assert sandbox["env"]["SAFACTORY_DOCKER_MAX_CONCURRENT_DOWNLOADS"] == "1"
    assert sandbox["env"]["SAFACTORY_DOCKER_MAX_DOWNLOAD_ATTEMPTS"] == "10"
    assert sandbox["env"]["SAFACTORY_DOCKER_PULL_RETRIES"] == "10"
    assert sandbox["env"]["SAFACTORY_DOCKER_PULL_TIMEOUT_S"] == "900"
    assert sandbox["env"]["SAFACTORY_REGISTRY_HOST_IP"] == "10.102.254.2"
    assert sandbox["env"]["SAFACTORY_RUNTIME_IMAGE_CACHE_DIR"].startswith(
        "/sandbox-data/results/coding-agent-runtime-image-cache"
    )
def test_render_agent_start_injects_registry_auth_without_mutating_template(
    tmp_path: Path,
) -> None:
    auths = '{"registry-v2.h.pjlab.org.cn":{"username":"ak","password":"sk"}}'
    output = render_agent_start(
        template=EXAMPLE / "coding_agent_start.sandbox.yaml",
        output_dir=tmp_path,
        docker_auths=auths,
        registry_host_ip="10.102.254.2",
        image_cache_dir="/sandbox-data/results/coding-agent/cache/run-1",
        image_cache_load_only=True,
    )
    env = yaml.safe_load(output.read_text(encoding="utf-8"))["container"]["env"]

    assert env["SAFACTORY_DOCKER_AUTHS"] == auths
    assert env["SAFACTORY_REGISTRY_HOST_IP"] == "10.102.254.2"
    assert env["SAFACTORY_RUNTIME_IMAGE_CACHE_DIR"] == (
        "/sandbox-data/results/coding-agent/cache/run-1"
    )
    assert env["SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY"] == "1"
    starts = load_agent_start_config(str(output))
    embedded = starts["coding_agent"]["sandbox"]["embedded_files"]
    assert all(Path(item["source"]).is_absolute() for item in embedded)
    assert all(Path(item["source"]).is_file() for item in embedded)
    template = yaml.safe_load(
        (EXAMPLE / "coding_agent_start.sandbox.yaml").read_text(encoding="utf-8")
    )
    assert "SAFACTORY_DOCKER_AUTHS" not in template["container"]["env"]


def test_render_agent_start_rejects_non_results_cache(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="below /sandbox-data/results"):
        render_agent_start(
            template=EXAMPLE / "coding_agent_start.sandbox.yaml",
            output_dir=tmp_path,
            docker_auths='{"registry.example":{"username":"ak","password":"sk"}}',
            registry_host_ip="10.102.254.2",
            image_cache_dir="/sandbox-data/coding-agent/cache/run-1",
        )


def test_registry_auth_uses_rjob_credentials(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "rjob:\n  access_key: test-ak\n  secret_key: test-sk\n",
        encoding="utf-8",
    )

    auths = yaml.safe_load(load_registry_auth(config))

    assert auths == {
        "registry-v2.h.pjlab.org.cn": {
            "username": "test-ak",
            "password": "test-sk",
        }
    }


def test_global_sandbox_config_is_valid_with_credentials(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("OPEN_SANDBOX_API_KEY", "ak:sk")
    monkeypatch.setenv("OPEN_SANDBOX_PROJECT", "ailab-evobox")
    output = render_config(
        template=EXAMPLE / "config.safactory_v2.yaml",
        gateway_base_url="http://coding-agent.example.org/v1/sessions",
        output_dir=tmp_path,
    )
    sandbox = load_sandbox_global_config(str(output))

    assert sandbox["command_timeout_s"] == 4200
    assert sandbox["lifecycle_minutes"] == 80
    assert sandbox["startup_concurrency"] == 8
    assert sandbox["volumes"][0]["mountPath"] == "/sandbox-data"


@pytest.mark.parametrize(
    ("pool_size", "expected"),
    [(0, 8), (1, 8), (4, 8), (5, 8), (108, 8), (318, 8)],
)
def test_sandbox_startup_concurrency_is_fixed_at_eight(
    pool_size: int, expected: int
) -> None:
    assert derive_sandbox_startup_concurrency(pool_size) == expected


@pytest.mark.parametrize("configured", [1, 8, 56, 108])
def test_sandbox_manager_honors_startup_concurrency(configured: int) -> None:
    manager = AgentPoolManager(
        {
            "mode": "sandbox",
            "pool_size": 108,
            "cluster": {"sandbox": {"startup_concurrency": configured}},
        },
        data_manager=object(),
    )

    assert manager._allocator.startup_concurrency == configured
    assert manager._startup_concurrency == configured
    assert manager._pool._fill_sem._value == configured


def test_sandbox_normalization_honors_global_and_agent_startup_overrides() -> None:
    assert _normalize_sandbox_config({})["startup_concurrency"] == 8
    assert _normalize_sandbox_config({"startup_concurrency": 1})["startup_concurrency"] == 1
    config = _normalize_sandbox_config(
        {"startup_concurrency": 108},
        agent_overrides={"startup_concurrency": 1},
    )
    assert config["startup_concurrency"] == 1


def test_render_config_defaults_to_eight_and_accepts_positive_override(tmp_path: Path) -> None:
    template = tmp_path / "legacy.yaml"
    template.write_text("sandbox:\n  startup_concurrency: 108\n", encoding="utf-8")
    output = render_config(
        template=template, gateway_base_url="http://gateway.example/v1/sessions",
        output_dir=tmp_path / "runtime",
    )
    assert yaml.safe_load(output.read_text())["sandbox"]["startup_concurrency"] == 8
    overridden = render_config(
        template=template, gateway_base_url="http://gateway.example/v1/sessions",
        output_dir=tmp_path / "serial", startup_concurrency=1,
    )
    assert yaml.safe_load(overridden.read_text())["sandbox"]["startup_concurrency"] == 1
    with pytest.raises(ValueError, match="must be positive"):
        render_config(
            template=template, gateway_base_url="http://gateway.example/v1/sessions",
            output_dir=tmp_path / "invalid", startup_concurrency=0,
        )


def test_environment_uses_v2_buffer_runtime_not_direct_slime_adapter() -> None:
    environment = (EXAMPLE / "env.safactory_v2.sh").read_text(encoding="utf-8")

    assert 'AIEVOBOX_MODE="sandbox"' in environment
    assert 'ROLLOUT_FUNCTION_PATH="rl.slime_generator.generate_rollout"' not in environment
    assert 'source "${SCRIPT_DIR}/env.rjob.sh"' in environment
    assert 'AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-128}"' in environment
    assert "SLIME_AGENT_SANDBOX_BACKEND" not in environment
    assert "slime_sandbox_generate" not in environment


def test_environment_explicitly_disables_rl_monkey_patches() -> None:
    environment = (EXAMPLE / "env.safactory_v2.sh").read_text(encoding="utf-8")
    submit = (EXAMPLE / "submit_safactory_v2_32gpu.sh").read_text(encoding="utf-8")

    assert 'export SAFACTORY_RL_PATCHES=""' in environment
    assert "export FUSED_VOCAB_LOGPROB=0" in environment
    assert '"SAFACTORY_RL_PATCHES="' in submit
    assert '"FUSED_VOCAB_LOGPROB=0"' in submit


def test_environment_uses_native_transformer_engine_rmsnorm() -> None:
    environment = (EXAMPLE / "env.safactory_v2.sh").read_text(encoding="utf-8")
    prepare = (EXAMPLE / "prepare_safactory_v2_training.sh").read_text(encoding="utf-8")

    assert "/root/slime}/scripts/models/qwen3.5-35B-A3B.sh" in environment
    assert "--transformer-impl transformer_engine" in environment
    assert "qwen35_h200_spec" not in environment
    assert "qwen35_h200_spec" not in prepare
    assert "SequenceParallelRMSNorm" not in prepare


def test_submit_uses_four_gpu_nodes_and_v2_entrypoint() -> None:
    submit = (EXAMPLE / "submit_safactory_v2_32gpu.sh").read_text(encoding="utf-8")

    assert "--replicas=4" in submit
    assert "--gpu=8" in submit
    assert "--cpu=82" in submit
    assert "--memory=524288" in submit
    assert "--enable-self-health=true" in submit
    assert "--enable-auto-replace-node=true" in submit
    assert "CODING_AGENT_RJOB_NEGATIVE_TAGS" in submit
    assert "--negative-tags" in submit
    assert "rjob_entrypoint.safactory_v2.sh" in submit
    assert "SLIME_AGENT_SANDBOX_BACKEND" not in submit


def test_qwen38_submit_isolates_and_resets_rollout_database() -> None:
    submit = (
        EXAMPLE / "submit_safactory_v2_qwen38_27b_32gpu.sh"
    ).read_text(encoding="utf-8")

    assert "coding_agent_qwen3_8_27b_safactory_v2_${RJOB_METADATA_NAME}.db" in submit
    assert "CODING_AGENT_SANDBOX_RESET_SQLITE_DB" in submit
    assert "must be below /sandbox-data/results" in submit
    assert (
        "/sandbox-data/results/coding-agent-runtime-image-cache-${RJOB_METADATA_NAME}"
        in submit
    )
