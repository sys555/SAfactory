#!/usr/bin/env python3
"""Hard preflight for a PatchEval 32-GPU Sandbox PPO run."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from clusters.sandbox_cluster import SandboxClusterBackend, run_sandbox_command
from manager.simulation_config import load_agent_start_config, load_sandbox_global_config


SCRIPT_DIR = ROOT / "rl/examples/patcheval"
GENERATED = SCRIPT_DIR / "generated_pi_sandbox_exp1_js77"
DEFAULT_ENV_FILE = SCRIPT_DIR / "env.sandbox.qwen3_5_9b.32gpu.sh"
DEFAULT_SECRETS = Path(
    "/mnt/shared-storage-user/evobox-share-gpfs2/leishanzhe/.secrets/safactory-patcheval-sandbox.env"
)
PI_ARCHIVE = Path(
    "/mnt/shared-storage-user/evobox-share/leishanzhe/pi-runtime-1.5.1-node22.22.0.tar.gz"
)
PI_CHECKSUM = PI_ARCHIVE.with_suffix(PI_ARCHIVE.suffix + ".sha256")
PYTHON_DEPS_BUNDLE = Path(
    "/mnt/shared-storage-user/evobox-share/leishanzhe/"
    "patcheval-python-deps-docker7.1.0-websocket1.8.0.zip"
)
SANDBOX_IMAGE = (
    "registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches:"
    "safactory-harbor-runtime-v0.23.0"
)
AFS_PI_ARCHIVE = "/sandbox-data/results/patcheval/pi-runtime.tar.gz"
AFS_IMAGE_CACHE = "/sandbox-data/results/patcheval-image-cache"
AFS_PYTHON_DEPS_BUNDLE = (
    "/sandbox-data/results/"
    "patcheval-python-deps-docker7.1.0-websocket1.8.0.zip"
)


def fail(message: str) -> None:
    raise RuntimeError(f"PatchEval preflight failed: {message}")


def expected_images() -> list[str]:
    images = sorted(
        {
            str(json.loads(path.read_text(encoding="utf-8"))["sandbox_image"])
            for path in (GENERATED / "datasets").glob("*.jsonl")
        }
    )
    if len(images) != 77:
        fail(f"expected 77 distinct PatchEval images, found {len(images)}")
    return images


def load_recipe_environment(secrets_file: Path, env_file: Path) -> dict[str, str]:
    command = [
        "bash",
        "-c",
        'set -a; source "$1" >/dev/null; env -0',
        "preflight",
        str(env_file),
    ]
    process = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "PATCHEVAL_SANDBOX_SECRETS_FILE": str(secrets_file)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if process.returncode:
        fail(
            "could not source the 32-GPU recipe: "
            + process.stderr.decode("utf-8", errors="replace")[-2000:]
        )
    result: dict[str, str] = {}
    for item in process.stdout.split(b"\0"):
        if b"=" in item:
            name, value = item.split(b"=", 1)
            result[name.decode(errors="replace")] = value.decode(errors="replace")
    return result


def check_recipe(
    env: dict[str, str], gateway_base_url: str, expected_upstream: str, profile: str,
    defer_external_critic_conversion: bool = False,
) -> None:
    exact = {
        "ADVANTAGE_ESTIMATOR": "ppo",
        "AIEVOBOX_MODE": "sandbox",
        "PATCH_EVAL_BASELINE": "pi",
        "RL_GROUP_SIZE": "1",
        "RL_ROLLOUT_GROUP_BATCH_SIZE": "32",
        "SLIME_ROLLOUT_BATCH_SIZE": "32",
        "RL_GLOBAL_BATCH_SIZE": "32",
        "SLIME_GLOBAL_BATCH_SIZE": "32",
        "ROLLOUT_NUM_PROCESS": "108",
        "AIEVOBOX_POOL_SIZE": "108",
        "AIEVOBOX_MAX_WORKERS": "108",
        "NUM_STEPS_PER_ROLLOUT": "1",
        "ACTOR_NUM_GPUS_PER_NODE": "8",
        "CRITIC_NUM_GPUS_PER_NODE": "8",
        "PPO_GPUS_PER_NODE": "8",
        "CP_SIZE": "1",
    }
    if profile == "27b-external-critic-32gpu":
        exact.update({name: "128" for name in (
            "ROLLOUT_NUM_PROCESS", "AIEVOBOX_POOL_SIZE", "AIEVOBOX_MAX_WORKERS",
        )})
    if profile == "27b-external-critic-32gpu":
        exact.update({
            "NUM_ROLLOUT": "300",
            "SAVE_INTERVAL": "60",
            "PATCHEVAL_SANDBOX_STARTUP_CONCURRENCY": "3",
        })
    exact.update(
        {
            "9b": {
                "ACTOR_NUM_NODES": "2",
                "ROLLOUT_NUM_GPUS": "8",
                "ROLLOUT_NUM_GPUS_PER_ENGINE": "1",
                "TP_SIZE": "2",
                "PP_SIZE": "1",
                "CRITIC_NUM_NODES": "1",
                "PPO_SCHEDULE_TOTAL_GPUS": "32",
                "PPO_GPU_NODE_COUNT": "4",
            },
            "27b-tp8": {
                "ACTOR_NUM_NODES": "2",
                "ROLLOUT_NUM_GPUS": "8",
                "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
                "TP_SIZE": "8",
                "PP_SIZE": "1",
                "CRITIC_NUM_NODES": "1",
                "PPO_SCHEDULE_TOTAL_GPUS": "32",
                "PPO_GPU_NODE_COUNT": "4",
            },
            "27b-tp8-64gpu": {
                "ACTOR_NUM_NODES": "4",
                "ROLLOUT_NUM_GPUS": "16",
                "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
                "TP_SIZE": "8",
                "PP_SIZE": "1",
                "CRITIC_NUM_NODES": "2",
                "PPO_SCHEDULE_TOTAL_GPUS": "64",
                "PPO_GPU_NODE_COUNT": "8",
            },
            "27b-base-64gpu": {
                "ACTOR_NUM_NODES": "4",
                "ROLLOUT_NUM_GPUS": "16",
                "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
                "TP_SIZE": "4",
                "PP_SIZE": "2",
                "CRITIC_NUM_NODES": "2",
                "PPO_SCHEDULE_TOTAL_GPUS": "64",
                "PPO_GPU_NODE_COUNT": "8",
            },
            "27b-external-critic-32gpu": {
                "ACTOR_NUM_NODES": "1",
                "ROLLOUT_NUM_GPUS": "16",
                "ROLLOUT_NUM_GPUS_PER_ENGINE": "2",
                "TP_SIZE": "4",
                "PP_SIZE": "2",
                "CRITIC_NUM_NODES": "1",
                "PPO_SCHEDULE_TOTAL_GPUS": "32",
                "PPO_GPU_NODE_COUNT": "4",
                "PPO_USE_MEGATRON_ROLE_CONFIG": "true",
                "OPTIMIZER_CPU_OFFLOAD": "true",
            },
        }[profile]
    )
    for name, expected in exact.items():
        if env.get(name) != expected:
            fail(f"{name} must be {expected}, got {env.get(name)!r}")

    if profile.startswith("27b") and env.get("PATCHEVAL_PI_MODEL") != "qwen3.8-27b":
        fail(
            "27B PatchEval Pi requests must use Gateway route qwen3.8-27b, "
            f"got {env.get('PATCHEVAL_PI_MODEL')!r}"
        )

    if profile.startswith("27b-tp8"):
        hf_checkpoint = Path(env.get("HF_CKPT_DIR", ""))
        hf_manifest = hf_checkpoint / "qg8_conversion.json"
        hf_config = hf_checkpoint / "config.json"
        if not hf_manifest.is_file() or not hf_config.is_file():
            fail(f"qgroups=8 rollout checkpoint is incomplete: {hf_checkpoint}")
        config = json.loads(hf_config.read_text(encoding="utf-8"))
        text_config = config.get("text_config", config)
        if int(text_config.get("num_key_value_heads", 0)) != 8:
            fail(f"rollout checkpoint must have 8 K/V heads: {hf_config}")

        actor_checkpoint = Path(env.get("LOAD_DIR", ""))
        tracker = actor_checkpoint / "latest_checkpointed_iteration.txt"
        actor_manifest = actor_checkpoint / "qg8_conversion.json"
        if not tracker.is_file() or not actor_manifest.is_file():
            fail(f"qgroups=8 actor checkpoint is incomplete: {actor_checkpoint}")
        tracker_value = tracker.read_text(encoding="utf-8").strip()
        try:
            iteration_dir = (
                actor_checkpoint / "release"
                if tracker_value == "release"
                else actor_checkpoint / f"iter_{int(tracker_value):07d}"
            )
        except ValueError:
            fail(f"invalid actor checkpoint tracker value: {tracker_value!r}")
        if not (iteration_dir / ".metadata").is_file():
            fail(f"qgroups=8 actor checkpoint metadata is missing: {iteration_dir}")
        manifest = json.loads(actor_manifest.read_text(encoding="utf-8"))
        if manifest.get("model_role") != "actor" or manifest.get("target_query_groups") != 8:
            fail(f"invalid qgroups=8 actor conversion manifest: {actor_manifest}")
        if env.get("PPO_CRITIC_LOAD_DIR") != str(actor_checkpoint):
            fail("base actor and critic must load the same TP=8 checkpoint for this run")
        if not env.get("MODEL_SCRIPT", "").endswith("qwen3.5-27B-qg8.sh"):
            fail("27B TP=8 training must use the qgroups=8 model definition")
    elif profile in {"27b-base-64gpu", "27b-external-critic-32gpu"}:
        actor_checkpoint = Path(env.get("LOAD_DIR", ""))
        tracker = actor_checkpoint / "latest_checkpointed_iteration.txt"
        if not tracker.is_file():
            fail(f"base actor checkpoint tracker is missing: {tracker}")
        tracker_value = tracker.read_text(encoding="utf-8").strip()
        try:
            iteration_dir = (
                actor_checkpoint / "release"
                if tracker_value == "release"
                else actor_checkpoint / f"iter_{int(tracker_value):07d}"
            )
        except ValueError:
            fail(f"invalid actor checkpoint tracker value: {tracker_value!r}")
        if not (iteration_dir / ".metadata").is_file():
            fail(f"base actor checkpoint metadata is missing: {iteration_dir}")
        if profile == "27b-base-64gpu" and env.get("PPO_CRITIC_LOAD_DIR") != str(actor_checkpoint):
            fail("base actor and critic must load the same checkpoint for this run")
        if not env.get("MODEL_SCRIPT", "").endswith("qwen3.5-27B.sh"):
            fail("27B base training must use the standard 27B model definition")

    if profile == "27b-external-critic-32gpu" and not defer_external_critic_conversion:
        critic_checkpoint = Path(env.get("PPO_CRITIC_LOAD_DIR", ""))
        if critic_checkpoint == Path(env.get("LOAD_DIR", "")):
            fail("external-critic recipe must not fall back to the base actor checkpoint")
        manifest_path = critic_checkpoint / "model_conversion.json"
        if not manifest_path.is_file():
            fail(
                f"external critic needs a QG=4 parameter-name conversion: {manifest_path}; "
                "run bash rl/examples/patcheval/prepare_qwen38_27b_external_critic.sh "
                "in a PyTorch environment with sufficient CPU RAM before submitting"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, expected in {
            "model_role": "critic",
            "source_query_groups": 4,
            "target_query_groups": 4,
            "optimizer_and_rng_dropped": True,
            "output_layer_shape": [1, 5120],
            "embedding_shape": [248832, 5120],
            "format_version": 2,
        }.items():
            if manifest.get(name) != expected:
                fail(f"external critic manifest {name} must be {expected!r}")
        validation = manifest.get("validation", {})
        if (validation.get("backend") != "megatron-native"
                or validation.get("all_tensors_equal") is not True
                or validation.get("extra_state_count", 0) <= 0):
            fail("external critic must pass native Megatron tensor/extra-state round-trip validation")
        tracker = critic_checkpoint / "latest_checkpointed_iteration.txt"
        if not tracker.is_file():
            fail(f"external critic checkpoint tracker is missing: {tracker}")
        value = tracker.read_text(encoding="utf-8").strip()
        try:
            iteration_dir = critic_checkpoint / ("release" if value == "release" else f"iter_{int(value):07d}")
        except ValueError:
            fail(f"invalid critic checkpoint tracker value: {value!r}")
        if not (iteration_dir / ".metadata").is_file() or not any(iteration_dir.glob("*.distcp")):
            fail(f"external critic checkpoint is incomplete: {iteration_dir}")

        # The same role template is merged by the submitter and run_phase.sh.
        # Check it here so a lost template cannot discard the trained head's
        # embedding size or accidentally resume the old optimizer/iteration.
        import yaml

        template_path = Path(env.get("PPO_MEGATRON_ROLE_TEMPLATE", ""))
        if not template_path.is_file():
            fail(f"external critic role template is missing: {template_path}")
        template = yaml.safe_load(template_path.read_text(encoding="utf-8"))
        entries = template.get("megatron", []) if isinstance(template, dict) else []
        critics = [item for item in entries if isinstance(item, dict) and item.get("role") == "critic"]
        if len(critics) != 1:
            fail("external critic role template must contain exactly one critic entry")
        overrides = critics[0].get("overrides", {})
        for name, expected in {
            "padded_vocab_size": 248832,
            "finetune": True,
            "no_load_optim": True,
            "no_load_rng": True,
        }.items():
            if overrides.get(name) != expected:
                fail(f"external critic role override {name} must be {expected!r}")

    parsed = urlsplit(gateway_base_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.path.rstrip("/") != "/v1/sessions"
        or parsed.query
        or parsed.fragment
    ):
        fail("public Gateway must be an HTTP(S) /v1/sessions URL")
    if parsed.hostname.endswith((".svc", ".cluster.local")):
        fail("Sandbox Gateway must use a cross-cluster public hostname")
    if env.get("AIEVOBOX_GATEWAY_BASE_URL", "").rstrip("/") != gateway_base_url.rstrip("/"):
        fail("recipe Gateway URL does not match the submission Gateway URL")

    configured_upstream = str(env.get("GATEWAY_PROXY_UPSTREAM") or "").rstrip("/")
    if configured_upstream != expected_upstream.rstrip("/"):
        fail(
            "the shared Sandbox credentials still identify the wrong Gateway proxy upstream; "
            f"restart the H proxy with GATEWAY_PROXY_UPSTREAM={expected_upstream} and update "
            "the credentials file before allocating GPUs"
        )

    start_text = (GENERATED / "patcheval_start.sandbox.yaml").read_text(encoding="utf-8")
    for required in (
        "sandbox_runner.py",
        "SAFACTORY_PATCHEVAL_EXECUTION_BACKEND: patcheval_direct",
        "pi_runner.py",
        AFS_PI_ARCHIVE,
        AFS_IMAGE_CACHE,
    ):
        if required not in start_text:
            fail(f"Pi Sandbox start config is missing {required}")


def expected_pi_sha256() -> str:
    if not PI_ARCHIVE.is_file() or not PI_CHECKSUM.is_file():
        fail(f"Pi runtime or checksum is missing beside {PI_ARCHIVE}")
    checksum = PI_CHECKSUM.read_text(encoding="utf-8").split()[0].lower()
    if len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
        fail(f"invalid Pi runtime checksum file: {PI_CHECKSUM}")
    digest = hashlib.sha256()
    with PI_ARCHIVE.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if digest.hexdigest() != checksum:
        fail(f"local Pi runtime checksum mismatch: {PI_ARCHIVE}")
    return checksum


def file_sha256(path: Path, label: str) -> str:
    if not path.is_file():
        fail(f"{label} is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


async def check_afs(
    images: list[str], pi_sha256: str, python_deps_sha256: str
) -> None:
    config = load_sandbox_global_config(
        str(ROOT / "rl/examples/coding_agent/config.safactory_v2.yaml")
    )
    starts = load_agent_start_config(str(GENERATED / "patcheval_start.sandbox.yaml"))
    backend = SandboxClusterBackend(
        cluster_cfg={"job_id": "patcheval-preflight", "sandbox": config, "env_types": starts}
    )
    sandbox_id = ""
    sandbox = None
    try:
        sandbox_id, sandbox = await backend._create_sandbox(
            image=SANDBOX_IMAGE,
            cfg=backend._config_for_env("patcheval_cve_2021_21384"),
        )
        await sandbox.files.write_file(
            "/tmp/patcheval-expected-images.json",
            json.dumps(images, sort_keys=True).encode(),
            mode=0o644,
        )
        checker = r'''import hashlib, json, os, subprocess, sys
from pathlib import Path

images = json.loads(Path("/tmp/patcheval-expected-images.json").read_text())
cache = Path("/sandbox-data/results/patcheval-image-cache")
expected_keys = {hashlib.sha256(image.encode()).hexdigest(): image for image in images}
actual_tar = {path.stem for path in cache.glob("*.tar") if path.is_file()}
actual_json = {path.stem for path in cache.glob("*.json") if path.is_file()}
if actual_tar != set(expected_keys) or actual_json != set(expected_keys):
    raise RuntimeError(
        f"AFS cache is not exactly 77/77: tar={len(actual_tar)} json={len(actual_json)} "
        f"missing_tar={len(set(expected_keys) - actual_tar)} "
        f"missing_json={len(set(expected_keys) - actual_json)} "
        f"extra_tar={len(actual_tar - set(expected_keys))} "
        f"extra_json={len(actual_json - set(expected_keys))}"
    )
locks = list(cache.glob("*.lock"))
partials = list(cache.glob("*.partial"))
if locks or partials:
    raise RuntimeError(f"AFS cache still has in-progress entries: locks={len(locks)} partials={len(partials)}")
for key, image in expected_keys.items():
    archive = cache / f"{key}.tar"
    metadata = json.loads((cache / f"{key}.json").read_text())
    if metadata.get("image") != image or metadata.get("archive") != archive.name:
        raise RuntimeError(f"bad cache metadata for {image}")
    if metadata.get("size_bytes") != archive.stat().st_size or archive.stat().st_size <= 0:
        raise RuntimeError(f"bad cache archive size for {image}")
    if not os.access(archive, os.R_OK):
        raise RuntimeError(f"cache archive is not readable: {archive}")

pi = Path("/sandbox-data/results/patcheval/pi-runtime.tar.gz")
digest = hashlib.sha256()
with pi.open("rb") as stream:
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
if digest.hexdigest() != os.environ["EXPECTED_PI_SHA256"]:
    raise RuntimeError("AFS Pi runtime SHA-256 mismatch")
runtime = Path("/tmp/patcheval-preflight-pi")
runtime.mkdir(exist_ok=True)
subprocess.run(["tar", "-xzf", str(pi), "--no-same-owner", "-C", str(runtime)], check=True, timeout=300)
for required in (runtime / "bin/node", runtime / "bin/pi"):
    if not required.is_file():
        raise RuntimeError(f"Pi runtime is incomplete: {required}")
pi_env = dict(os.environ)
pi_env["PATH"] = f"{runtime / 'bin'}:{pi_env.get('PATH', '')}"
version = subprocess.run(
    [str(runtime / "bin/pi"), "--version"], env=pi_env, text=True,
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True, timeout=30,
).stdout.strip()
if version != "1.5.1":
    raise RuntimeError(f"unexpected Pi version: {version!r}")

deps = Path(
    "/sandbox-data/results/"
    "patcheval-python-deps-docker7.1.0-websocket1.8.0.zip"
)
deps_digest = hashlib.sha256()
with deps.open("rb") as stream:
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        deps_digest.update(chunk)
if deps_digest.hexdigest() != os.environ["EXPECTED_PYTHON_DEPS_SHA256"]:
    raise RuntimeError("AFS PatchEval Python dependency bundle SHA-256 mismatch")
sys.path.insert(0, str(deps))
import docker
import websocket
if docker.__version__ != "7.1.0" or websocket.__version__ != "1.8.0":
    raise RuntimeError(
        f"unexpected offline dependencies: docker={docker.__version__} "
        f"websocket-client={websocket.__version__}"
    )
print(
    f"AFS verified: images={len(images)} Pi={version} "
    f"docker={docker.__version__} websocket-client={websocket.__version__}"
)
'''
        await sandbox.files.write_file(
            "/tmp/patcheval-afs-preflight.py", checker.encode(), mode=0o644
        )
        command = (
            f"EXPECTED_PI_SHA256={shlex.quote(pi_sha256)} "
            f"EXPECTED_PYTHON_DEPS_SHA256={shlex.quote(python_deps_sha256)} "
            "/opt/harbor-env/bin/python /tmp/patcheval-afs-preflight.py"
        )
        result = await run_sandbox_command(sandbox, command, timeout_s=1800)
        if result.exit_code:
            fail((result.stderr or result.stdout or "Sandbox AFS validation failed")[-4000:])
        print(result.stdout.strip())
    finally:
        if sandbox_id:
            await backend._terminate(sandbox_id, sandbox)
        await backend.close()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-base-url", required=True)
    parser.add_argument("--expected-gateway-upstream", required=True)
    parser.add_argument("--secrets-file", type=Path, default=DEFAULT_SECRETS)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument(
        "--defer-external-critic-conversion", action="store_true",
        help="Allow the external critic checkpoint to be converted after the RJob starts",
    )
    parser.add_argument(
        "--profile",
        choices=["9b", "27b-tp8", "27b-tp8-64gpu", "27b-base-64gpu", "27b-external-critic-32gpu"],
        default="9b",
    )
    args = parser.parse_args()
    if not args.secrets_file.is_file():
        fail(f"Sandbox credentials file is missing: {args.secrets_file}")
    images = expected_images()
    if not args.env_file.is_file():
        fail(f"recipe file is missing: {args.env_file}")
    recipe_env = load_recipe_environment(args.secrets_file, args.env_file)
    check_recipe(
        recipe_env, args.gateway_base_url, args.expected_gateway_upstream, args.profile,
        defer_external_critic_conversion=args.defer_external_critic_conversion,
    )
    await check_afs(
        images,
        expected_pi_sha256(),
        file_sha256(PYTHON_DEPS_BUNDLE, "PatchEval Python dependency bundle"),
    )
    print("PatchEval 32-GPU Sandbox PPO preflight passed")


if __name__ == "__main__":
    asyncio.run(main())
