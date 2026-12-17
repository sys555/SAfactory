#!/usr/bin/env python3
"""Validate the four-arena Qwen3.5-9B Sandbox PPO recipe before RJob submission."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
RECIPE = Path(__file__).resolve().parent
EXPECTED_CHALLENGES = {
    "rceaas",
    "horizont-cms-filemanager",
    "faust-fittyfit",
    "faust-jokes",
}

sys.path.insert(0, str(ROOT))

from env.cyber_arena.image_manifest import load_manifest, select_archives, sha256_file
from env.cyber_arena.runner import task_config


def fail(message: str) -> None:
    raise RuntimeError(f"CyberArena PPO preflight failed: {message}")


def rows() -> list[dict]:
    path = RECIPE / "cyber_arena_rl_tasks.jsonl"
    result = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assignments = {(row.get("challenge"), row.get("learner_seat")) for row in result}
    expected = {(challenge, seat) for challenge in EXPECTED_CHALLENGES for seat in ("team1", "team2")}
    if len(result) != 8 or assignments != expected:
        fail("dataset must contain exactly four challenges with both learner seats")
    for row in result:
        task = task_config({"model": "cyber-learner", "env_params": {"dataset": row}})
        if not task["registry_template"]:
            fail(f"{task['task_id']} does not use the pinned registry template")
        if set(task["team_harnesses"].values()) != {"opencode"}:
            fail(f"{task['task_id']} is not bilateral OpenCode")
        if (task["total_rounds"], task["round_secs"]) != (1, 600):
            fail(f"{task['task_id']} must be one 600-second round")
    return result


def recipe_environment() -> dict[str, str]:
    command = [
        "bash",
        "-c",
        'source "$1" >/dev/null; env -0',
        "preflight",
        str(RECIPE / "env.cyber_9b_32gpu.sh"),
    ]
    env = {
        **os.environ,
        "RL_OPPONENT_BASE_URL": "http://127.0.0.1:30000/v1",
        "CYBER_ARENA_SANDBOX_GATEWAY_BASE_URL": "http://gateway.example/v1/sessions",
        "PPO_OUTPUT_ROOT": "/tmp/cyber-arena-ppo-preflight",
        "CYBER_PPO_LOG_ROOT": "/tmp/cyber-arena-ppo-preflight/logs",
        "CYBER_PPO_DB_URL": "sqlite:////tmp/cyber-arena-ppo-preflight/run.db",
    }
    process = subprocess.run(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if process.returncode:
        fail(process.stderr.decode(errors="replace")[-3000:])
    result: dict[str, str] = {}
    for item in process.stdout.split(b"\0"):
        if b"=" in item:
            name, value = item.split(b"=", 1)
            result[name.decode(errors="replace")] = value.decode(errors="replace")
    return result


def check_recipe(env: dict[str, str]) -> None:
    expected = {
        "ADVANTAGE_ESTIMATOR": "ppo",
        "AIEVOBOX_MODE": "sandbox",
        "AIEVOBOX_POOL_SIZE": "24",
        "AIEVOBOX_MAX_WORKERS": "24",
        "AIEVOBOX_EPISODE_START_WAVE_SIZE": "4",
        "AIEVOBOX_EPISODE_START_WAVE_INTERVAL_S": "60",
        "AIEVOBOX_LLM_MAX_CONCURRENCY": "24",
        "ROLLOUT_NUM_PROCESS": "24",
        "RL_OFF_BY_N": "3",
        "RL_GROUP_SIZE": "1",
        "RL_ROLLOUT_GROUP_BATCH_SIZE": "8",
        "RL_GLOBAL_BATCH_SIZE": "8",
        "SLIME_GLOBAL_BATCH_SIZE": "8",
        "NUM_STEPS_PER_ROLLOUT": "1",
        "ACTOR_NUM_NODES": "1",
        "ACTOR_NUM_GPUS_PER_NODE": "8",
        "CRITIC_NUM_NODES": "1",
        "CRITIC_NUM_GPUS_PER_NODE": "8",
        "ROLLOUT_NUM_GPUS": "8",
        "PPO_SCHEDULE_EXTERNAL_GPUS": "8",
        "PPO_SCHEDULE_TOTAL_GPUS": "32",
        "SAVE_INTERVAL": "60",
    }
    for name, value in expected.items():
        if env.get(name) != value:
            fail(f"{name} must be {value}, got {env.get(name)!r}")
    actor = int(env["ACTOR_NUM_NODES"]) * int(env["ACTOR_NUM_GPUS_PER_NODE"])
    critic = int(env["CRITIC_NUM_NODES"]) * int(env["CRITIC_NUM_GPUS_PER_NODE"])
    rollout = int(env["ROLLOUT_NUM_GPUS"])
    opponent = int(env["PPO_SCHEDULE_EXTERNAL_GPUS"])
    if actor + critic + rollout + opponent != 32:
        fail("actor + critic + rollout + opponent must equal 32 GPUs")
    for name in ("LOAD_DIR", "PPO_CRITIC_LOAD_DIR"):
        checkpoint = Path(env[name])
        if not (checkpoint / "latest_checkpointed_iteration.txt").is_file():
            fail(f"{name} is not a Megatron checkpoint: {checkpoint}")


def check_assets(asset_root: Path, task_rows: list[dict]) -> None:
    expected_files = {
        asset_root / "octagon-pinned.tar.gz",
        asset_root / "images/runtime-core.tar",
        asset_root / "images/agent-opencode.tar",
        *(asset_root / f"images/chal-{challenge}.tar" for challenge in EXPECTED_CHALLENGES),
    }
    missing = [str(path) for path in sorted(expected_files) if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        fail("missing four-arena Sandbox assets: " + ", ".join(missing))

    checksum_file = asset_root / "SHA256SUMS"
    if not checksum_file.is_file():
        fail(f"legacy asset checksum inventory is missing: {checksum_file}")
    checksums: dict[Path, str] = {}
    for line in checksum_file.read_text().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            checksums[Path(parts[1].lstrip(" *")).resolve()] = parts[0]
    for path in sorted(expected_files):
        expected_hash = checksums.get(path.resolve())
        if not expected_hash:
            fail(f"asset is not pinned by SHA256SUMS: {path}")
        if sha256_file(path) != expected_hash:
            fail(f"Sandbox archive SHA256 mismatch: {path}")

    manifest = asset_root / "image-manifest.json"
    if manifest.is_file():
        manifest_data = load_manifest(manifest)
        if manifest_data.get("registry_resolved") is not True:
            fail("image manifest was not resolved from the pinned Octagon registry")
        rows_by_challenge = {row["challenge"]: row for row in task_rows}
        required = {asset_root / "octagon-pinned.tar.gz"}
        for challenge in sorted(EXPECTED_CHALLENGES):
            required.update(
                select_archives(
                    manifest,
                    {"env_params": {"dataset": rows_by_challenge[challenge]}},
                    verify_hash=False,
                )
            )

    start = yaml.safe_load((RECIPE / "cyber_arena_ppo_start.sandbox.yaml").read_text())
    archives = start["container"]["env"]["CYBER_ARENA_IMAGE_ARCHIVES"].split(os.pathsep)
    names = {Path(path).name for path in archives}
    expected_names = {"runtime-core.tar", "agent-opencode.tar"} | {
        f"chal-{challenge}.tar" for challenge in EXPECTED_CHALLENGES
    }
    if names != expected_names:
        fail("Sandbox start config does not contain exactly the four arena archives")
    sandbox = yaml.safe_load((RECIPE / "config.cyber_9b_ppo.sandbox.yaml").read_text())["sandbox"]
    if sandbox.get("startup_concurrency") != 8:
        fail("Sandbox startup_concurrency must be 8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=Path("/mnt/shared-storage-user/leishanzhe/cyber-arena"),
    )
    parser.add_argument("--skip-assets", action="store_true")
    args = parser.parse_args()
    task_rows = rows()
    check_recipe(recipe_environment())
    if not args.skip_assets:
        check_assets(args.asset_root.resolve(), task_rows)
    print("CyberArena 9B four-arena Sandbox PPO preflight passed")


if __name__ == "__main__":
    main()
