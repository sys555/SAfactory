from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest
import yaml

from rl.examples.ppo_campaign_1123.reward import (
    preserve_swe_reward_for_ppo,
    scale_verifier_reward_for_ppo,
)


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "rl" / "examples" / "ppo_campaign_1123"


class Sample:
    def __init__(self, reward: float):
        self.reward = reward

    def get_reward_value(self, _args):
        return self.reward


def test_reward_scaling():
    raw, rewards = scale_verifier_reward_for_ppo(None, [Sample(0), Sample(5), Sample(10)])
    assert raw == [0.0, 5.0, 10.0]
    assert rewards == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("reward", [-1, 10.1, float("nan")])
def test_reward_scaling_rejects_invalid_values(reward):
    with pytest.raises(ValueError):
        scale_verifier_reward_for_ppo(None, [Sample(reward)])


def test_swe_reward_preserves_success_and_failure():
    raw, rewards = preserve_swe_reward_for_ppo(None, [Sample(0), Sample(1)])
    assert raw == rewards == [0.0, 1.0]
    assert raw is not rewards
    assert preserve_swe_reward_for_ppo(None, []) == ([], [])


@pytest.mark.parametrize("reward", [-1, 1.1, 10, float("nan"), float("inf")])
def test_swe_reward_rejects_invalid_values(reward):
    with pytest.raises(ValueError, match="SWE PPO expects"):
        preserve_swe_reward_for_ppo(None, [Sample(reward)])


def test_schedule_gpu_contracts():
    schedule = yaml.safe_load((RECIPE / "schedule.yaml").read_text())
    assert len(schedule["stages"]) == 4
    for stage in schedule["stages"]:
        assert stage["actor_critic_gpus"] == stage["actor_gpus"] + stage["critic_gpus"]
        assert stage["total_gpus"] == (
            stage.get("physical_training_gpus", stage["actor_critic_gpus"])
            + stage["rollout_gpus"]
            + stage["frozen_opponent_gpus"]
        )
    assert [stage["total_gpus"] for stage in schedule["stages"]] == [96, 96, 32, 80]


def test_cyber_dataset_is_balanced_and_uses_frozen_route():
    rows = [
        json.loads(line)
        for line in (RECIPE / "cyber_arena_rl_tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(rows) == 8
    assert {(row["challenge"], row["learner_seat"]) for row in rows} == {
        (challenge, seat)
        for challenge in (
            "rceaas",
            "horizont-cms-filemanager",
            "faust-fittyfit",
            "faust-jokes",
        )
        for seat in ("team1", "team2")
    }
    assert {row["opponent"]["model"] for row in rows} == {"cyber-opponent"}
    assert {row["learner_harness"] for row in rows} == {"opencode"}
    assert {row["opponent"]["harness"] for row in rows} == {"opencode"}
    assert {row["registry_template"] for row in rows} == {True}
    assert {row["round_config"]["mode"] for row in rows} == {"async"}
    assert {
        (row["round_config"]["total_rounds"], row["round_config"]["round_secs"])
        for row in rows
    } == {(1, 1200)}


def test_cyber_9b_ppo_uses_twenty_four_sandboxes_and_batch_eight():
    env = os.environ.copy()
    env.update(
        PPO_RUN_ID="pytest-cyber9-ppo",
        RL_OPPONENT_BASE_URL="http://127.0.0.1:30000/v1",
        CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL="http://gateway.example/v1/sessions",
    )
    command = (
        f'source "{RECIPE / "env.cyber_9b_32gpu.sh"}"; '
        "printf '%s|' "
        '"$ADVANTAGE_ESTIMATOR" "$AIEVOBOX_MODE" "$AIEVOBOX_POOL_SIZE" '
        '"$AIEVOBOX_MAX_WORKERS" "$ROLLOUT_NUM_PROCESS" "$RL_GROUP_SIZE" '
        '"$RL_ROLLOUT_GROUP_BATCH_SIZE" "$RL_GLOBAL_BATCH_SIZE" '
        '"$ROLLOUT_NUM_GPUS" "$ACTOR_NUM_GPUS_PER_NODE" '
        '"$CRITIC_NUM_GPUS_PER_NODE" "$PPO_SCHEDULE_EXTERNAL_GPUS" '
        '"$PPO_SCHEDULE_TOTAL_GPUS" "$SAVE_INTERVAL" "$OUTPUT_ROOT" '
        '"$RL_OFF_BY_N"'
    )
    result = subprocess.run(
        ["bash", "-c", command], cwd=ROOT, env=env, check=True,
        capture_output=True, text=True,
    )
    assert result.stdout == (
        "ppo|sandbox|24|24|24|1|8|8|8|8|8|8|32|60|"
        "/mnt/shared-storage-user/evobox-share/leishanzhe/model|3|"
    )

    sandbox = yaml.safe_load(
        (RECIPE / "config.cyber_9b_ppo.sandbox.yaml").read_text()
    )["sandbox"]
    assert sandbox["startup_concurrency"] == 8

    start = yaml.safe_load(
        (RECIPE / "cyber_arena_ppo_start.sandbox.yaml").read_text()
    )
    archives = start["container"]["env"]["CYBER_ARENA_IMAGE_ARCHIVES"].split(os.pathsep)
    assert len(archives) == 6
    assert start["sandbox"]["resource"] == {"cpu": "8", "memory": "32Gi"}


def test_all_envs_select_classic_ppo_and_separate_critic_checkpoints():
    common = (RECIPE / "common.sh").read_text()
    assert "export ADVANTAGE_ESTIMATOR=ppo" in common
    assert "export USE_KL_LOSS=false" in common
    assert "export PPO_NORMALIZE_ADVANTAGES=\"${PPO_NORMALIZE_ADVANTAGES:-false}\"" in common
    assert 'PPO_NUM_CRITIC_ONLY_STEPS="${PPO_NUM_CRITIC_ONLY_STEPS:-2}"' in common
    assert "export EPS_CLIP_HIGH=\"${PPO_CLIP_HIGH:-0.28}\"" in common
    assert "export LLM_TOP_P=1.0" in common
    assert "export SLIME_ROLLOUT_TOP_P=1.0" in common
    assert "export WANDB_RANDOM_SUFFIX=false" in common
    assert "ROLLOUT_TASK_TYPE=cyber_arena" not in common

    cyber9 = (RECIPE / "env.cyber_9b_32gpu.sh").read_text()
    assert "export ROLLOUT_TASK_TYPE=cyber_arena" in cyber9

    for name in (
        "env.coding_agent_9b_24gpu.sh",
        "env.coding_agent_27b_96gpu.sh",
        "env.cyber_9b_32gpu.sh",
        "env.cyber_27b_80gpu.sh",
    ):
        content = (RECIPE / name).read_text()
        assert "PPO_CRITIC_LOAD_DIR" in content
        assert "PPO_CRITIC_SAVE_DIR" in content
        assert "PPO_SCHEDULE_TOTAL_GPUS" in content


def test_27b_recipe_has_only_27b_checkpoint_defaults():
    content = (RECIPE / "env.cyber_27b_80gpu.sh").read_text()
    assert "CYBER_PPO_27B_ACTOR_LOAD_DIR" in content
    assert "CYBER_PPO_27B_CRITIC_LOAD_DIR" in content
    assert "Qwen3.5-9B_megatron" not in content


def test_rjob_stage_node_counts_match_learner_gpu_budgets():
    content = (RECIPE / "submit_rjob.sh").read_text()
    assert "coding9)\n    learner_nodes=4" in content
    assert "coding27)\n    learner_nodes=6" in content
    assert "cyber9)\n    learner_nodes=3" in content
    assert "cyber27)\n    learner_nodes=9" in content
    assert "one separately managed 8-GPU frozen-opponent node" in content


def test_coding9_rjob_uses_safactory_sandbox_runtime():
    submit = (RECIPE / "submit_rjob.sh").read_text()
    entrypoint = (RECIPE / "rjob_entrypoint.sh").read_text()
    sandbox_env = (RECIPE / "env.coding_agent_9b_24gpu.sandbox.sh").read_text()
    config = yaml.safe_load((RECIPE / "coding_agent_9b_config.sandbox.yaml").read_text())
    start = yaml.safe_load((RECIPE / "coding_agent_9b_start.sandbox.yaml").read_text())

    assert 'env_file="${SCRIPT_DIR}/env.coding_agent_9b_24gpu.sandbox.sh"' in submit
    assert 'PPO_SKIP_DATASET_PREPARE:-false' in submit
    assert '"PPO_SANDBOX_MODE=true"' in submit
    assert 'coding_tasks_per_batch="${CODING_PPO_9B_TASKS_PER_BATCH:-32}"' in submit
    assert 'coding_train_batch_size="${CODING_PPO_9B_TRAIN_BATCH_SIZE:-32}"' in submit
    assert 'coding_num_steps_per_rollout="${CODING_PPO_9B_NUM_STEPS_PER_ROLLOUT:-1}"' in submit
    assert 'coding_rollout_trajectories="$((coding_group_size * coding_tasks_per_batch))"' in submit
    assert 'sandbox_pool_size="${CODING_AGENT_SANDBOX_POOL_SIZE:-${default_candidate_pool}}"' in submit
    assert 'sandbox_oversample="${CODING_AGENT_SANDBOX_OVERSAMPLE:-${default_sandbox_oversample}}"' in submit
    assert '"CODING_AGENT_SANDBOX_POOL_SIZE=${sandbox_pool_size}"' in submit
    assert '"CODING_AGENT_SANDBOX_MAX_WORKERS=${sandbox_max_workers}"' in submit
    assert '"CODING_AGENT_SANDBOX_OVERSAMPLE=${sandbox_oversample}"' in submit
    assert '"SAFACTORY_DOCKER_AUTHS=${sandbox_auths}"' in submit
    assert 'sandbox_cache_load_only="${SAFACTORY_RUNTIME_IMAGE_CACHE_LOAD_ONLY:-false}"' in submit
    assert "ensure_rank0_adapter_service.py" in submit
    assert "prepare_safactory_v2_training.sh" in entrypoint
    assert 'PPO_RAY_CPUS_PER_NODE="${PPO_RAY_CPUS_PER_NODE:-16}"' in entrypoint
    assert '--num-gpus=8 --num-cpus="${PPO_RAY_CPUS_PER_NODE}"' in entrypoint
    assert 'HEAD_READY_FILE="${STATUS_ROOT}/${PPO_RAY_LAUNCH_ID}.ray-head-ready"' in entrypoint
    assert 'mv -f "${head_ready_tmp}" "${HEAD_READY_FILE}"' in entrypoint
    assert 'Ray head readiness marker was not published' in entrypoint
    assert "Checking Ray Job Agent" in entrypoint
    assert 'ray job submit --address="http://${HEAD_IP}:8265"' in entrypoint
    assert "PPO_RAY_CPUS_PER_NODE PPO_RAY_LAUNCH_ID PPO_RAY_JOB_AGENT_MAX_ATTEMPTS" in submit
    assert "rank0-service-reconciler.log" in entrypoint
    assert 'export AIEVOBOX_MODE="sandbox"' in sandbox_env
    assert 'AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-${CODING_PPO_9B_CANDIDATE_POOL_SIZE:-48}}"' in sandbox_env
    assert 'RL_OVERSAMPLE="${CODING_AGENT_SANDBOX_OVERSAMPLE:-0}"' in sandbox_env
    assert config["environments"][0]["dataset"].endswith("/swe_smith.train.parquet")
    assert config["environments"][0]["env_params"]["reward_source"] == "runner"
    assert start["sandbox"]["lifecycle_minutes"] * 60 >= 4200 + 600
    assert start["sandbox"]["resource"] == {"cpu": "2", "memory": "4Gi"}


def test_coding27_rjob_uses_dedicated_safactory_sandbox_route():
    submit = (RECIPE / "submit_rjob.sh").read_text()
    env = (RECIPE / "env.coding_agent_27b_96gpu.sh").read_text()
    sandbox_env = (RECIPE / "env.coding_agent_27b_96gpu.sandbox.sh").read_text()

    assert 'env_file="${SCRIPT_DIR}/env.coding_agent_27b_96gpu.sandbox.sh"' in submit
    assert "s-20261113131000-q38c1" in submit
    assert 'default_sandbox_service="slime-ca-q38-27b-codex-sbx-adapter"' in submit
    assert 'default_candidate_pool="${CODING_PPO_CANDIDATE_POOL_SIZE:-108}"' in submit
    assert '"CODING_PPO_CANDIDATE_POOL_SIZE=${sandbox_pool_size}"' in submit
    assert 'source "${PPO_SANDBOX_DIR}/env.coding_agent_27b_96gpu.sh"' in sandbox_env
    assert 'export AIEVOBOX_MODE="sandbox"' in sandbox_env
    assert 'ROLLOUT_NUM_PROCESS="${CODING_PPO_CANDIDATE_POOL_SIZE:-108}"' in env
    assert 'AIEVOBOX_POOL_SIZE="${CODING_AGENT_SANDBOX_POOL_SIZE:-108}"' in sandbox_env


@pytest.mark.parametrize(
    (
        "name",
        "expected_total",
        "expected_actor_nodes",
        "expected_critic_nodes",
        "expected_rollout",
    ),
    [
        ("env.coding_agent_9b_24gpu.sh", "32", "1", "1", "16"),
        ("env.coding_agent_27b_96gpu.sh", "64", "4", "2", "16"),
        ("env.cyber_9b_32gpu.sh", "32", "1", "1", "8"),
        ("env.cyber_27b_80gpu.sh", "80", "4", "1", "32"),
    ],
)
def test_sourced_envs_resolve_to_ppo(
    name,
    expected_total,
    expected_actor_nodes,
    expected_critic_nodes,
    expected_rollout,
):
    env = os.environ.copy()
    env.update(
        PPO_RUN_ID=f"pytest-{name}",
        RL_OPPONENT_BASE_URL="http://127.0.0.1:30000/v1",
        CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL="http://gateway.example/v1/sessions",
    )
    command = (
        f'source "{RECIPE / name}"; '
        "printf '%s|%s|%s|%s|%s|%s|%s|%s|%s' "
        '"$ADVANTAGE_ESTIMATOR" "$PPO_SCHEDULE_TOTAL_GPUS" '
        '"$ACTOR_NUM_NODES" "$CRITIC_NUM_NODES" "$ROLLOUT_NUM_GPUS" '
        '"$USE_KL_LOSS" "$REF_LOAD_DIR" "$LLM_TOP_P" "$SLIME_ROLLOUT_TOP_P"'
    )
    result = subprocess.run(
        ["bash", "-c", command],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    assert result.stdout == (
        f"ppo|{expected_total}|{expected_actor_nodes}|{expected_critic_nodes}|"
        f"{expected_rollout}|false||1.0|1.0"
    )


def test_shared_launcher_passes_independent_critic_resources_and_top_p():
    content = (ROOT / "rl" / "run_slime_generator.sh").read_text()
    assert '--critic-num-nodes "${CRITIC_NUM_NODES}"' in content
    assert '--critic-num-gpus-per-node "${CRITIC_NUM_GPUS_PER_NODE}"' in content
    assert 'ROLLOUT_ARGS+=(--rollout-top-p "${SLIME_ROLLOUT_TOP_P}")' in content


def test_preflight_requires_real_megatron_checkpoints():
    content = (RECIPE / "preflight.sh").read_text()
    assert '${LOAD_DIR}/latest_checkpointed_iteration.txt' in content
    assert '${PPO_CRITIC_LOAD_DIR}/latest_checkpointed_iteration.txt' in content
    assert 'WANDB_RANDOM_SUFFIX:-}" == false' in content


def test_coding_9b_smoke_uses_converted_9b_checkpoint_and_real_actor_updates():
    content = (RECIPE / "env.coding_agent_9b_24gpu.sh").read_text()
    assert "Qwen3.5-9B_megatron" in content
    assert "qwen3.5-9B.sh" in content
    assert "PPO_NUM_CRITIC_ONLY_STEPS" not in content
    assert 'CODING_PPO_9B_NUM_ROLLOUT:-60' in content
    assert 'CODING_AGENT_EPOCH="${CODING_PPO_9B_DATA_EPOCHS:-1}"' in content
    assert 'CODING_PPO_9B_CRITIC_LR_WARMUP_ITERS:-4' in content
    assert 'CODING_PPO_9B_CANDIDATE_POOL_SIZE:-48' in content
    assert 'SAFACTORY_RL_PATCHES="force_log_probs_recompute,pynvml_compat,exclusive_gpu_topology"' in content


@pytest.mark.parametrize(
    ("name", "physical_train", "physical_rollout", "node_count"),
    [
        ("env.coding_agent_9b_24gpu.sh", "16", "16", "4"),
        ("env.coding_agent_27b_96gpu.sh", "48", "16", "8"),
    ],
)
def test_coding_recipes_cover_every_gpu_node_with_exclusive_roles(
    name, physical_train, physical_rollout, node_count
):
    env = os.environ.copy()
    env["PPO_RUN_ID"] = f"pytest-exclusive-{name}"
    command = (
        f'source "{RECIPE / name}"; '
        "printf '%s|%s|%s|%s|%s' "
        '"$PPO_PHYSICAL_TRAIN_GPUS" "$PPO_PHYSICAL_ROLLOUT_GPUS" '
        '"$PPO_GPU_NODE_COUNT" "$PPO_GPUS_PER_NODE" "$SAFACTORY_RL_PATCHES"'
    )
    result = subprocess.run(
        ["bash", "-c", command],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    assert result.stdout == (
        f"{physical_train}|{physical_rollout}|{node_count}|8|"
        "force_log_probs_recompute,pynvml_compat,exclusive_gpu_topology"
    )


@pytest.mark.parametrize(
    ("name", "override", "rollout_gpus", "train_gpus", "engine_gpus", "nodes"),
    [
        ("env.coding_agent_9b_24gpu.sh", "CODING_PPO_9B_ROLLOUT_NUM_GPUS", 8, 16, 1, 3),
        ("env.coding_agent_9b_24gpu.sh", "CODING_PPO_9B_ROLLOUT_NUM_GPUS", 16, 16, 1, 4),
        ("env.coding_agent_27b_96gpu.sh", "CODING_PPO_ROLLOUT_NUM_GPUS", 32, 48, 2, 10),
    ],
)
def test_reduced_rollout_topology_preserves_training_and_batch(
    tmp_path, name, override, rollout_gpus, train_gpus, engine_gpus, nodes
):
    env = os.environ.copy()
    env.update({
        override: str(rollout_gpus),
        "PPO_RUN_ID": "pytest-reduced-rollout",
        "PPO_OUTPUT_ROOT": str(tmp_path / "models"),
        "CODING_PPO_LOG_ROOT": str(tmp_path / "logs27"),
        "CODING_PPO_9B_LOG_ROOT": str(tmp_path / "logs9"),
        "CODING_AGENT_WANDB_DIR": str(tmp_path / "wandb"),
    })
    command = (
        f'source "{RECIPE / name}"; '
        "printf '%s|' "
        '"$PPO_PHYSICAL_TRAIN_GPUS" "$ROLLOUT_NUM_GPUS" '
        '"$PPO_PHYSICAL_ROLLOUT_GPUS" "$PPO_SCHEDULE_ROLLOUT_GPUS" '
        '"$PPO_GPU_NODE_COUNT" "$PPO_SCHEDULE_TOTAL_GPUS" '
        '"$ROLLOUT_NUM_GPUS_PER_ENGINE" "$CODING_AGENT_ROLLOUT_TRAJECTORIES" '
        '"$RL_GLOBAL_BATCH_SIZE" "$NUM_STEPS_PER_ROLLOUT" "$ADVANTAGE_ESTIMATOR"'
    )
    result = subprocess.run(
        ["bash", "-ec", command], check=True, capture_output=True, text=True,
        cwd=ROOT, env=env,
    )
    assert result.stdout == (
        f"{train_gpus}|{rollout_gpus}|{rollout_gpus}|{rollout_gpus}|"
        f"{nodes}|{train_gpus + rollout_gpus}|{engine_gpus}|32|32|1|ppo|"
    )


@pytest.mark.parametrize("stage,override", [
    ("coding9", "CODING_PPO_9B_ROLLOUT_NUM_GPUS"),
    ("coding27", "CODING_PPO_ROLLOUT_NUM_GPUS"),
])
@pytest.mark.parametrize("value", ["0", "7", "-8", "abc"])
def test_submit_rejects_invalid_rollout_node_sizes(stage, override, value):
    env = os.environ.copy()
    env.update({"PPO_SKIP_DATASET_PREPARE": "true", override: value})
    result = subprocess.run(
        ["bash", str(RECIPE / "submit_rjob.sh"), stage],
        capture_output=True, text=True, cwd=ROOT, env=env,
    )
    assert result.returncode == 2
    assert "positive multiple of 8" in result.stderr


def test_preflight_rejects_critic_warmup_that_reaches_total_optimizer_steps():
    content = (RECIPE / "preflight.sh").read_text()
    assert "total_optimizer_steps=$((NUM_ROLLOUT * NUM_STEPS_PER_ROLLOUT))" in content
    assert "PPO_CRITIC_LR_WARMUP_ITERS < total_optimizer_steps" in content


def test_coding_9b_rollout_matches_one_train_batch_and_allows_three_stale_versions():
    env = os.environ.copy()
    env["PPO_RUN_ID"] = "pytest-coding9-batch"
    command = (
        f'source "{RECIPE / "env.coding_agent_9b_24gpu.sh"}"; '
        "printf '%s|%s|%s|%s|%s|%s' "
        '"$CODING_AGENT_GROUP_SIZE" '
        '"$CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE" '
        '"$CODING_AGENT_ROLLOUT_TRAJECTORIES" '
        '"$CODING_AGENT_GLOBAL_BATCH_SIZE" '
        '"$NUM_STEPS_PER_ROLLOUT" '
        '"$RL_OFF_BY_N"'
    )
    result = subprocess.run(
        ["bash", "-c", command],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    assert result.stdout == "1|32|32|32|1|3"


def test_coding_9b_sandbox_uses_distinct_candidates():
    content = (RECIPE / "env.coding_agent_9b_24gpu.sandbox.sh").read_text()
    assert 'CODING_PPO_9B_CANDIDATE_POOL_SIZE:-48' in content
    assert 'CODING_AGENT_SANDBOX_OVERSAMPLE:-0' in content
    assert 'CODING_AGENT_ROLLOUT_STOP_AFTER_BATCH' not in content
    assert 'CODING_AGENT_ROLLOUT_POLL_TIMEOUT_S:-8' in content
    assert 'CODING_AGENT_ROLLOUT_FETCH_INTERVAL_S:-1' in content

    launcher = (ROOT / "rl" / "run_slime_generator.sh").read_text()
    assert r'\"SAFACTORY_TIMING_LOG\": \"${SAFACTORY_TIMING_LOG}\"' in launcher
    assert r'\"AIEVOBOX_POOL_SIZE\": \"${AIEVOBOX_POOL_SIZE:-0}\"' in launcher
    assert 'AIEVOBOX_ROLLOUT_STOP_AFTER_BATCH' not in launcher
    assert r'\"AIEVOBOX_ROLLOUT_POLL_TIMEOUT_S\":' in launcher
    assert r'\"AIEVOBOX_ROLLOUT_FETCH_INTERVAL_S\":' in launcher

    generator = (ROOT / "rl" / "slime_generator.py").read_text()
    assert 'os.environ.get("ROLLOUT_NUM_PROCESS")' in generator
    assert '"num_process": configured_num_process' in generator


def test_coding_27b_rollout_matches_one_train_batch():
    env = os.environ.copy()
    env["PPO_RUN_ID"] = "pytest-coding27-batch"
    command = (
        f'source "{RECIPE / "env.coding_agent_27b_96gpu.sh"}"; '
        "printf '%s|%s|%s|%s|%s|%s' "
        '"$CODING_AGENT_GROUP_SIZE" '
        '"$CODING_AGENT_ROLLOUT_GROUP_BATCH_SIZE" '
        '"$CODING_AGENT_ROLLOUT_TRAJECTORIES" '
        '"$CODING_AGENT_GLOBAL_BATCH_SIZE" '
        '"$NUM_STEPS_PER_ROLLOUT" '
        '"$SAVE_INTERVAL"'
    )
    result = subprocess.run(
        ["bash", "-c", command],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    assert result.stdout == "1|32|32|32|1|60"


def test_preflight_balances_rollout_and_optimizer_batches():
    content = (RECIPE / "preflight.sh").read_text()
    assert "RL_ROLLOUT_GROUP_BATCH_SIZE * RL_GROUP_SIZE" in content
    assert "RL_GLOBAL_BATCH_SIZE * NUM_STEPS_PER_ROLLOUT" in content


def test_9b_converter_resolves_its_own_directory_synchronously():
    content = (ROOT / "rl" / "convert_hf_to_megatron_qwen3_5_9b.sh").read_text()
    assert '&>/dev/null && pwd)' in content
    assert '&>/dev/null & pwd)' not in content


def test_opponent_server_loads_pynvml_compatibility_patch():
    content = (RECIPE / "serve_opponent.sh").read_text()
    assert 'rl/patches${PYTHONPATH:+:${PYTHONPATH}}' in content
    assert "pynvml_compat" in content


def test_combined_cyber9_rjob_gang_contains_learner_and_opponent():
    submit = (RECIPE / "submit_cyber9_combined_rjob.sh").read_text()
    entrypoint = (RECIPE / "rjob_cyber9_combined_entrypoint.sh").read_text()
    nvml_prepare = (RECIPE / "prepare_nvml_runtime.sh").read_text()
    assert "--replicas=4" in submit
    assert '--charged-group="${PPO_CHARGED_GROUP:-safeshared_sp_gpu}"' in submit
    assert "LEARNER_NODES=3" in entrypoint
    assert "OPPONENT_RANK=3" in entrypoint
    assert "RL_OPPONENT_BASE_URL" in entrypoint
    assert "printf 'start\\n'" in entrypoint
    assert '"CYBER_PPO_SANDBOX_CONCURRENCY=24"' in submit
    assert '"CYBER_PPO_OFF_BY_N=3"' in submit
    assert '"PPO_SANDBOX_MODE=true"' in submit
    assert "preflight_cyber9_ppo.py" in submit
    assert "CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL" in submit
    assert 'CYBER_ARENA_SKIP_PRECREATE_SERVICE:-false' in submit
    assert "prepare_nvml_runtime.sh" in entrypoint
    assert entrypoint.index("prepare_nvml_runtime.sh") < entrypoint.index(
        'if [[ "${NODE_RANK}" -eq "${OPPONENT_RANK}" ]]'
    )
    assert 'NVML_VERSION="${SLIME_AGENT_NVML_VERSION:-13.595.45}"' in nvml_prepare
    assert '"nvidia-ml-py==${NVML_VERSION}"' in nvml_prepare
    assert 'hasattr(pynvml, "nvmlDeviceGetMemoryAffinity")' in nvml_prepare

    generic_submit = (RECIPE / "submit_rjob.sh").read_text()
    assert 'if [[ "${STAGE}" == cyber9 ]]' in generic_submit
    assert 'exec bash "${SCRIPT_DIR}/submit_cyber9_combined_rjob.sh"' in generic_submit


def test_campaign_rjob_ray_readiness_check_does_not_import_ray():
    content = (RECIPE / "rjob_entrypoint.sh").read_text()
    assert "ray list nodes" in content
    assert "ray.shutdown()" not in content


def test_campaign_uses_slime_megatron_role_config_for_critic_checkpoint():
    common = (RECIPE / "common.sh").read_text()
    content = (RECIPE / "run_phase.sh").read_text()
    launcher = (ROOT / "rl" / "run_slime_generator.sh").read_text()
    assert 'PPO_USE_MEGATRON_ROLE_CONFIG="${PPO_USE_MEGATRON_ROLE_CONFIG:-true}"' in common
    assert "render_megatron_ppo_config.py" in content
    assert '--critic-load "${PPO_CRITIC_LOAD_DIR}"' in content
    assert 'MEGATRON_ARGS+=(--megatron-config-path "${MEGATRON_CONFIG_PATH}")' in launcher
    assert 'if is_true "${PPO_USE_MEGATRON_ROLE_CONFIG:-false}"' in launcher


def test_megatron_role_config_separates_actor_and_critic(tmp_path):
    output = tmp_path / "megatron_ppo.yaml"
    subprocess.run(
        [
            "python3",
            str(RECIPE / "render_megatron_ppo_config.py"),
            "--output",
            str(output),
            "--actor-load",
            "/model/base",
            "--actor-save",
            "/model/run/actor",
            "--actor-lr",
            "5e-7",
            "--critic-load",
            "/model/base",
            "--critic-save",
            "/model/run/critic",
            "--critic-lr",
            "1e-6",
            "--critic-lr-warmup-iters",
            "20",
        ],
        check=True,
    )
    entries = {item["role"]: item["overrides"] for item in yaml.safe_load(output.read_text())["megatron"]}
    assert entries["actor"] == {"load": "/model/base", "save": "/model/run/actor", "lr": 5e-7}
    assert entries["critic"] == {
        "load": "/model/base",
        "save": "/model/run/critic",
        "lr": 1e-6,
        "lr_warmup_iters": 20,
    }


def test_run_phase_paths_cannot_be_overwritten_by_sourced_environment():
    content = (RECIPE / "run_phase.sh").read_text()
    assert 'PPO_PHASE_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")"' in content
    assert 'bash "${PPO_PHASE_SCRIPT_DIR}/preflight.sh"' in content
    assert 'bash "${PPO_PHASE_REPO_ROOT}/rl/run_buffer_server.sh"' in content
    assert 'bash "${PPO_PHASE_REPO_ROOT}/rl/run_slime_generator.sh"' in content
    assert 'bash "${SCRIPT_DIR}/preflight.sh"' not in content
