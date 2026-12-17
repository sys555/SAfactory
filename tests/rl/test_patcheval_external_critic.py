from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

import pytest
import yaml

from rl.examples.ppo_campaign_1123.render_megatron_ppo_config import _config


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "rl/examples/patcheval"
TEMPLATE = RECIPE / "megatron_ppo.external_critic.yaml"
ENV_FILE = RECIPE / "env.sandbox.qwen3_8_27b.external_critic.32gpu.sh"


def _render_args(**overrides):
    values = dict(
        actor_load="/actor/base", actor_save="/run/actor", actor_lr=5e-7,
        critic_load="/critic/converted", critic_save="/run/critic", critic_lr=1e-6,
        critic_lr_warmup_iters=4, role_template=TEMPLATE,
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_role_template_only_changes_critic_initialization():
    entries = {item["role"]: item["overrides"] for item in _config(_render_args())["megatron"]}
    assert entries["actor"] == {"load": "/actor/base", "save": "/run/actor", "lr": 5e-7}
    assert entries["critic"] == {
        "load": "/critic/converted", "save": "/run/critic", "lr": 1e-6,
        "lr_warmup_iters": 4, "padded_vocab_size": 248832,
        "finetune": True, "no_load_optim": True, "no_load_rng": True,
    }


@pytest.mark.parametrize("entries", [
    [{"role": "critic", "overrides": {"no-load-optim": True}}],
    [{"role": "critic"}, {"role": "critic"}],
    [{"role": "unknown"}],
])
def test_invalid_role_template_is_rejected(tmp_path, entries):
    template = tmp_path / "invalid.yaml"
    template.write_text(yaml.safe_dump({"megatron": entries}))
    with pytest.raises(ValueError):
        _config(_render_args(role_template=template))


def _recipe_env(tmp_path):
    secrets = tmp_path / "test-secrets.env"
    secrets.write_text("OPEN_SANDBOX_API_KEY=unit-test-only\n")
    variables = [
        "PPO_SCHEDULE_TOTAL_GPUS", "ACTOR_NUM_NODES", "CRITIC_NUM_NODES",
        "ROLLOUT_NUM_GPUS", "TP_SIZE", "PP_SIZE", "PPO_GPU_NODE_COUNT",
        "LOAD_DIR", "PPO_CRITIC_LOAD_DIR", "PPO_MEGATRON_ROLE_TEMPLATE",
        "NUM_ROLLOUT", "SAVE_INTERVAL", "RL_GLOBAL_BATCH_SIZE",
        "RL_ROLLOUT_GROUP_BATCH_SIZE", "AIEVOBOX_POOL_SIZE", "SAFACTORY_EVAL_KIND",
        "PPO_PHYSICAL_TRAIN_GPUS", "PPO_PHYSICAL_ROLLOUT_GPUS",
        "PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY",
        "AIEVOBOX_SANDBOX_CONFIG",
        "SAFACTORY_EVAL_INTERVAL", "SAFACTORY_SKIP_EVAL_BEFORE_TRAIN",
    ]
    env = {**os.environ,
        "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
        "SAFACTORY_RL_PATCHES": "pynvml_compat",
        "PATCHEVAL_SANDBOX_SECRETS_FILE": str(secrets),
        "PPO_OUTPUT_ROOT": str(tmp_path / "output"),
        "PPO_DB_ROOT": str(tmp_path / "db"),
        "PATCHEVAL_LOG_ROOT": str(tmp_path / "logs"),
        "PATCHEVAL_WANDB_DIR": str(tmp_path / "wandb"),
        "PATCHEVAL_PPO_CRITIC_LOAD_DIR": str(tmp_path / "critic"),
        "PPO_MEGATRON_ROLE_TEMPLATE": str(TEMPLATE),
    }
    command = 'set -e; source "$1" >/dev/null; shift; for key in "$@"; do printf "%s=%s\\n" "$key" "${!key}"; done'
    result = subprocess.run(
        ["bash", "-c", command, "test", str(ENV_FILE), *variables],
        env=env, cwd=ROOT, check=True, capture_output=True, text=True,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines())


def test_external_recipe_is_32gpu_tp4pp2_and_keeps_base_actor(tmp_path):
    env = _recipe_env(tmp_path)
    assert [env[key] for key in (
        "PPO_SCHEDULE_TOTAL_GPUS", "ACTOR_NUM_NODES", "CRITIC_NUM_NODES",
        "ROLLOUT_NUM_GPUS", "TP_SIZE", "PP_SIZE", "PPO_GPU_NODE_COUNT",
    )] == ["32", "1", "1", "16", "4", "2", "4"]
    assert env["LOAD_DIR"].endswith("/qwen3_8_27b_megatron")
    assert env["PPO_CRITIC_LOAD_DIR"] == str(tmp_path / "critic")
    assert env["PPO_MEGATRON_ROLE_TEMPLATE"] == str(TEMPLATE)
    assert [env[key] for key in (
        "NUM_ROLLOUT", "SAVE_INTERVAL", "RL_GLOBAL_BATCH_SIZE",
        "RL_ROLLOUT_GROUP_BATCH_SIZE", "AIEVOBOX_POOL_SIZE", "SAFACTORY_EVAL_KIND",
        "PPO_PHYSICAL_TRAIN_GPUS", "PPO_PHYSICAL_ROLLOUT_GPUS",
        "PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY",
    )] == ["300", "60", "32", "32", "128", "patcheval", "16", "16", "3"]
    runtime = yaml.safe_load(Path(env["AIEVOBOX_SANDBOX_CONFIG"]).read_text())
    assert runtime["sandbox"]["startup_concurrency"] == 3
    assert env["SAFACTORY_EVAL_INTERVAL"] == ""
    assert env["SAFACTORY_SKIP_EVAL_BEFORE_TRAIN"] == "true"


def _checker():
    # Exercise the pure configuration check without importing Sandbox clients.
    tree = ast.parse((RECIPE / "preflight_qwen35_9b_ppo_32gpu_sandbox.py").read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"fail", "check_recipe"}]
    namespace = dict(
        Path=Path, json=json, urlsplit=urlsplit, GENERATED=RECIPE / "generated_pi_sandbox_exp1_js77",
        AFS_PI_ARCHIVE="/sandbox-data/results/patcheval/pi-runtime.tar.gz",
        AFS_IMAGE_CACHE="/sandbox-data/results/patcheval-image-cache",
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "preflight", "exec"), namespace)
    return namespace["check_recipe"]


def _preflight_fixture(tmp_path):
    actor, critic = tmp_path / "actor", tmp_path / "critic"
    for root in (actor, critic):
        iteration = root / "iter_0000000"
        iteration.mkdir(parents=True)
        (root / "latest_checkpointed_iteration.txt").write_text("0")
        (iteration / ".metadata").touch()
        (iteration / "__0_0.distcp").touch()
    manifest = dict(
        model_role="critic", source_query_groups=4, target_query_groups=4,
        optimizer_and_rng_dropped=True, output_layer_shape=[1, 5120],
        embedding_shape=[248832, 5120],
        format_version=2,
        validation=dict(backend="megatron-native", all_tensors_equal=True, extra_state_count=193),
    )
    (critic / "model_conversion.json").write_text(json.dumps(manifest))
    env = dict(
        ADVANTAGE_ESTIMATOR="ppo", AIEVOBOX_MODE="sandbox", PATCH_EVAL_BASELINE="pi",
        RL_GROUP_SIZE="1", RL_ROLLOUT_GROUP_BATCH_SIZE="32", SLIME_ROLLOUT_BATCH_SIZE="32",
        RL_GLOBAL_BATCH_SIZE="32", SLIME_GLOBAL_BATCH_SIZE="32", ROLLOUT_NUM_PROCESS="128",
        AIEVOBOX_POOL_SIZE="128", AIEVOBOX_MAX_WORKERS="128", NUM_STEPS_PER_ROLLOUT="1",
        ACTOR_NUM_GPUS_PER_NODE="8", CRITIC_NUM_GPUS_PER_NODE="8", PPO_GPUS_PER_NODE="8",
        CP_SIZE="1", ACTOR_NUM_NODES="1", ROLLOUT_NUM_GPUS="16", ROLLOUT_NUM_GPUS_PER_ENGINE="2",
        TP_SIZE="4", PP_SIZE="2", CRITIC_NUM_NODES="1", PPO_SCHEDULE_TOTAL_GPUS="32",
        PPO_GPU_NODE_COUNT="4", PPO_USE_MEGATRON_ROLE_CONFIG="true", OPTIMIZER_CPU_OFFLOAD="true",
        PATCHEVAL_PI_MODEL="qwen3.8-27b", LOAD_DIR=str(actor), PPO_CRITIC_LOAD_DIR=str(critic),
        MODEL_SCRIPT="/root/slime/scripts/models/qwen3.5-27B.sh",
        PPO_MEGATRON_ROLE_TEMPLATE=str(TEMPLATE),
        NUM_ROLLOUT="300", SAVE_INTERVAL="60", PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY="3",
        AIEVOBOX_GATEWAY_BASE_URL="http://gateway.example/v1/sessions",
        GATEWAY_PROXY_UPSTREAM="http://patch.svc:8400",
    )
    return env, manifest


def test_preflight_accepts_converted_external_critic(tmp_path):
    env, _ = _preflight_fixture(tmp_path)
    _checker()(env, env["AIEVOBOX_GATEWAY_BASE_URL"], env["GATEWAY_PROXY_UPSTREAM"], "27b-external-critic-32gpu")


@pytest.mark.parametrize("field,value", [("target_query_groups", 8), ("output_layer_shape", [248832, 5120]), ("embedding_shape", [248320, 5120])])
def test_preflight_rejects_wrong_external_model(tmp_path, field, value):
    env, manifest = _preflight_fixture(tmp_path)
    manifest[field] = value
    (Path(env["PPO_CRITIC_LOAD_DIR"]) / "model_conversion.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match=field):
        _checker()(env, env["AIEVOBOX_GATEWAY_BASE_URL"], env["GATEWAY_PROXY_UPSTREAM"], "27b-external-critic-32gpu")


def test_preflight_rejects_raw_unconverted_critic(tmp_path):
    env, _ = _preflight_fixture(tmp_path)
    (Path(env["PPO_CRITIC_LOAD_DIR"]) / "model_conversion.json").unlink()
    with pytest.raises(RuntimeError, match="parameter-name conversion"):
        _checker()(env, env["AIEVOBOX_GATEWAY_BASE_URL"], env["GATEWAY_PROXY_UPSTREAM"], "27b-external-critic-32gpu")


def test_preflight_rejects_old_conversion_without_native_validation(tmp_path):
    env, manifest = _preflight_fixture(tmp_path)
    manifest.pop("format_version")
    manifest.pop("validation")
    (Path(env["PPO_CRITIC_LOAD_DIR"]) / "model_conversion.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="format_version"):
        _checker()(env, env["AIEVOBOX_GATEWAY_BASE_URL"], env["GATEWAY_PROXY_UPSTREAM"], "27b-external-critic-32gpu")
