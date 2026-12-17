from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import yaml


DEFAULT_LLM_DATASET = (
    Path(__file__).resolve().parent
    / "PatchEval"
    / "patcheval"
    / "exp_agent"
    / "sweagent"
    / "dataset.jsonl"
)
DEFAULT_CLAUDECODE_DATASET = (
    Path(__file__).resolve().parent
    / "PatchEval"
    / "patcheval"
    / "exp_agent"
    / "claudecode"
    / "dataset.jsonl"
)
DEFAULT_OPENHANDS_DATASET = DEFAULT_CLAUDECODE_DATASET
OFFICIAL_DATASET = (
    Path(__file__).resolve().parent
    / "PatchEval"
    / "patcheval"
    / "datasets"
    / "input.json"
)
SETTINGS = ("s1.1", "s1.2", "s1.3", "s1.4")
BASELINES = ("llm", "claudecode", "openhands", "opencode", "pi")
AGENT_EXPERIMENTS = ("exp1",)
TEMPLATE_DIR = OFFICIAL_DATASET.parent.parent / "exp_llm" / "prompt_templates"
SETTING_TEMPLATES = {
    "s1.1": TEMPLATE_DIR / "Default.txt",
    "s1.2": TEMPLATE_DIR / "Ablation_without_CoT.txt",
    "s1.3": TEMPLATE_DIR / "Ablation_without_Knowledge.txt",
    "s1.4": TEMPLATE_DIR / "Default.txt",
}
DEFAULT_OFFICIAL_RUNTIME = Path(
    "/mnt/shared-storage-user/evobox-share/leishanzhe/dataset/patcheval-runtime"
)


def _build_embedded_files(runner_path: Path, baseline: str) -> list[dict[str, str]]:
    """Build the embedded_files list for the RJob pod.

    Pi reuses the existing PatchEval repository and result helpers; OpenCode
    and Pi therefore also need their helper modules placed in /tmp.
    """
    files = [
        {
            "source": str(runner_path),
            "target": "/tmp/safactory-patcheval-runner.py",
        }
    ]
    if baseline in {"opencode", "pi"}:
        proxy_agent_path = runner_path.parent / "opencode_proxy_agent.py"
        if proxy_agent_path.is_file():
            files.append({
                "source": str(proxy_agent_path),
                "target": "/tmp/opencode_proxy_agent.py",
            })
        if baseline == "pi":
            opencode_runner_path = runner_path.parent / "opencode_runner.py"
            if opencode_runner_path.is_file():
                files.append({
                    "source": str(opencode_runner_path),
                    "target": "/tmp/opencode_runner.py",
                })
    return files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SAfactory configs for the Docker-backed PatchEval set")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="0 means all tasks")
    parser.add_argument("--official-dataset", type=Path, default=OFFICIAL_DATASET)
    parser.add_argument("--official-runtime-dir", type=Path, default=DEFAULT_OFFICIAL_RUNTIME)
    parser.add_argument("--baseline", choices=BASELINES, default="llm")
    parser.add_argument("--setting", choices=SETTINGS, default="s1.1")
    parser.add_argument("--agent-experiment", choices=AGENT_EXPERIMENTS, default="exp1")
    parser.add_argument("--agent-tool-limit", type=int, default=100)
    parser.add_argument("--claude-install-timeout-s", type=float, default=900.0)
    parser.add_argument("--claude-gateway-base-url", default="")
    parser.add_argument("--claude-model", default="")
    parser.add_argument("--claude-max-thinking-tokens", type=int, default=0)
    parser.add_argument("--openhands-install-timeout-s", type=float, default=900.0)
    parser.add_argument("--http-proxy", default="")
    parser.add_argument("--evaluation-timeout-s", type=float, default=3600.0)
    parser.add_argument("--shared-tmp", default="")
    parser.add_argument(
        "--no-proxy",
        default="host.docker.internal,localhost,127.0.0.1,::1",
    )
    # --- RJob mode ---
    parser.add_argument(
        "--mode",
        choices=["docker", "rjob", "sandbox"],
        default="docker",
        help="docker: CVE containers on one Docker host. rjob: each episode "
        "submitted as a cluster RJob pod pulling images from the registry.",
    )
    parser.add_argument("--sandbox-pi-runtime-root", default="/sandbox-data/results/patcheval/pi-runtime.tar.gz")
    parser.add_argument("--sandbox-image-cache-dir", default="/sandbox-data/results/patcheval-image-cache")
    parser.add_argument(
        "--rjob-name-prefix",
        default="patcheval",
        help="RJob name_prefix (RJob pod name component).",
    )
    parser.add_argument(
        "--rjob-registry",
        default="registry.h.pjlab.org.cn",
        help="RJob image registry host. In rjob mode, env_image is rewritten from "
        "the dataset's ghcr.io path to <registry>/<ns>/<repo>:<cve>-latest (the "
        "tag pushed by push_patcheval_images.sh).",
    )
    parser.add_argument(
        "--rjob-registry-ns",
        default="ailab-evobox-evobox_proxy",
        help="RJob image registry namespace.",
    )
    parser.add_argument(
        "--rjob-repo",
        default="patcheval",
        help="RJob image repository name.",
    )
    parser.add_argument(
        "--rjob-openhands-bin",
        default="/mnt/shared-storage-user/evobox-share/leishanzhe/openhands-install/openhands",
        help="Pre-downloaded openhands binary on shared storage; embedded into "
        "the RJob pod so the curl installer (flaky from pods) is skipped.",
    )
    parser.add_argument(
        "--rjob-opencode-bin",
        default="/mnt/shared-storage-user/leishanzhe/opencode-install/opencode",
        help="Pre-downloaded opencode binary on shared storage; embedded into "
        "the RJob pod so the npm/curl installer (flaky from pods) is skipped.",
    )
    parser.add_argument(
        "--rjob-pi-runtime-root",
        default="",
        help="Shared Pi/Node runtime directory accessible inside RJob pods.",
    )
    parser.add_argument(
        "--opencode-context-limit",
        type=int,
        default=131072,
        help="opencode model context limit (tokens). Written as limit.context in "
        "the opencode config (SaFactory_0911 style). Default 131072.",
    )
    parser.add_argument(
        "--opencode-output-limit",
        type=int,
        default=32768,
        help="opencode model output limit (tokens). Written as limit.output in "
        "the opencode config (SaFactory_0911 style). Default 32768.",
    )
    parser.add_argument(
        "--rjob-results-root",
        default="",
        help="safactory_results_root written into rjob env_params. Defaults to "
        "<repo>/results when empty.",
    )
    parser.add_argument(
        "--rjob-no-proxy",
        default="localhost,127.0.0.1,::1,10.0.0.0/8,100.96.0.0/12,.pjlab.org.cn",
        help="no_proxy for RJob pods (drops docker-only host.docker.internal "
        "and the docker-mode pod IP; 100.x gateway IPs are covered by "
        "100.96.0.0/12).",
    )
    parser.add_argument(
        "--rjob-mount-config",
        nargs="+",
        default=[
            "gpfs://gpfs1/leishanzhe:/mnt/shared-storage-user/leishanzhe",
            "gpfs://gpfs1/evobox-share:/mnt/shared-storage-user/evobox-share",
        ],
        help="Cluster gpfs mounts for the RJob pod (gpfs://<vol>/<path>:<target>).",
    )
    parser.add_argument("--rjob-cpu", type=int, default=2)
    parser.add_argument("--rjob-memory-mb", type=int, default=5120)
    parser.add_argument(
        "--rjob-custom-resources",
        nargs="+",
        default=["brainpp.cn/fuse=1"],
        help="RJob resources.custom_resources (resource=value).",
    )
    parser.add_argument(
        "--rjob-gateway-base-url",
        default="",
        help="If set, written uncommented as PATCHEVAL_OPENHANDS_GATEWAY_BASE_URL. "
        "If empty (default), left commented out — the runner uses the dynamic "
        "SAFACTORY_GATEWAY_BASE_URL injected by the launcher.",
    )
    return parser.parse_args()


def load_records(path: Path, limit: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_cves: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [
                field
                for field in ("cve_id", "image_name", "work_dir", "problem_statement")
                if not str(record.get(field) or "").strip()
            ]
            if missing:
                raise ValueError(f"{path}:{line_number} missing fields: {', '.join(missing)}")
            cve_id = str(record["cve_id"]).strip().upper()
            if cve_id in seen_cves:
                raise ValueError(f"{path}:{line_number} duplicate CVE: {cve_id}")
            seen_cves.add(cve_id)
            record["cve_id"] = cve_id
            records.append(record)
            if limit > 0 and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No PatchEval records found in {path}")
    return records


def load_official_records(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"{path} must contain a JSON array")
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not record.get("is_poc"):
            continue
        cve_id = str(record.get("cve_id") or "").strip().upper()
        if cve_id:
            result[cve_id] = record
    return result


def archive_name(image: str) -> str:
    image_name = image.rsplit("/", 1)[-1]
    if ":" in image_name:
        repository, tag = image_name.rsplit(":", 1)
    else:
        repository, tag = image_name, "latest"
    return f"{repository}-{tag}.tar"


def env_name(cve_id: str) -> str:
    return "patcheval_" + re.sub(r"[^a-z0-9]+", "_", cve_id.lower()).strip("_")


def write_configs(
    records: list[dict[str, Any]],
    official_records: dict[str, dict[str, Any]],
    baseline: str,
    setting: str,
    prompt_template: str,
    agent_experiment: str,
    output_dir: Path,
    archive_dir: Path | None,
    http_proxy: str,
    no_proxy: str,
    evaluation_timeout_s: float,
    shared_tmp: str,
    official_runtime_dir: Path,
    agent_tool_limit: int,
    claude_install_timeout_s: float,
    claude_gateway_base_url: str,
    claude_model: str,
    claude_max_thinking_tokens: int,
    openhands_install_timeout_s: float,
    mode: str = "docker",
    rjob_name_prefix: str = "patcheval",
    rjob_registry: str = "registry.h.pjlab.org.cn",
    rjob_registry_ns: str = "ailab-evobox-evobox_proxy",
    rjob_repo: str = "patcheval",
    rjob_openhands_bin: str = "",
    rjob_opencode_bin: str = "",
    rjob_pi_runtime_root: str = "",
    rjob_results_root: str = "",
    rjob_no_proxy: str = "localhost,127.0.0.1,::1,10.0.0.0/8,100.96.0.0/12,.pjlab.org.cn",
    rjob_mount_config: list[str] | None = None,
    rjob_cpu: int = 2,
    rjob_memory_mb: int = 5120,
    rjob_custom_resources: list[str] | None = None,
    rjob_gateway_base_url: str = "",
    opencode_context_limit: int = 131072,
    opencode_output_limit: int = 32768,
    sandbox_pi_runtime_root: str = "/sandbox-data/results/patcheval/pi-runtime.tar.gz",
    sandbox_image_cache_dir: str = "/sandbox-data/results/patcheval-image-cache",
) -> None:
    if baseline == "pi" and mode not in {"rjob", "sandbox"}:
        raise ValueError("The pi baseline requires --mode rjob or sandbox")
    if mode == "sandbox" and baseline != "pi":
        raise ValueError("Sandbox currently supports only the pi baseline")
    if baseline == "pi" and mode == "rjob" and not rjob_pi_runtime_root:
        raise ValueError("--rjob-pi-runtime-root is required for the pi baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = output_dir / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    environments: list[dict[str, Any]] = []
    agents: dict[str, Any] = {}
    rule_evaluator_path = Path(__file__).resolve().with_name("rule_evaluator.py")
    docker_adapter_path = Path(__file__).resolve().parent / "docker_archive_adapter" / "sitecustomize.py"
    official_root = OFFICIAL_DATASET.parent.parent
    runner_name = {
        "claudecode": "claudecode_runner.py",
        "openhands": "openhands_runner.py",
        "opencode": "opencode_runner.py",
        "pi": "pi_runner.py",
    }.get(baseline, "runner.py")
    runner_path = Path(__file__).resolve().with_name(runner_name)
    container_env = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATCHEVAL_OFFICIAL_ROOT": "/opt/patcheval",
        "NO_PROXY": no_proxy,
        "no_proxy": no_proxy,
    }
    if baseline == "claudecode":
        if not claude_gateway_base_url:
            raise ValueError("--claude-gateway-base-url is required for the Claude Code baseline")
        if not claude_model:
            raise ValueError("--claude-model is required for the Claude Code baseline")
        container_env.update(
            {
                "PATCHEVAL_CLAUDE_TOOL_LIMIT": str(agent_tool_limit),
                "PATCHEVAL_CLAUDE_INSTALL_TIMEOUT_S": str(claude_install_timeout_s),
                "PATCHEVAL_CLAUDE_GATEWAY_BASE_URL": claude_gateway_base_url,
                "PATCHEVAL_CLAUDE_MODEL": claude_model,
            }
        )
        if claude_max_thinking_tokens > 0:
            container_env["PATCHEVAL_CLAUDE_MAX_THINKING_TOKENS"] = str(
                claude_max_thinking_tokens
            )
    elif baseline == "openhands":
        if not claude_gateway_base_url:
            raise ValueError("--claude-gateway-base-url is required for the OpenHands baseline")
        if not claude_model:
            raise ValueError("--claude-model is required for the OpenHands baseline")
        container_env.update(
            {
                "PATCHEVAL_OPENHANDS_TOOL_LIMIT": str(agent_tool_limit),
                "PATCHEVAL_OPENHANDS_INSTALL_TIMEOUT_S": str(openhands_install_timeout_s),
                "PATCHEVAL_OPENHANDS_MODEL": claude_model,
                "PATCHEVAL_OPENHANDS_GATEWAY_BASE_URL": claude_gateway_base_url,
            }
        )
    elif baseline == "opencode":
        if not claude_gateway_base_url:
            raise ValueError("--claude-gateway-base-url is required for the OpenCode baseline")
        if not claude_model:
            raise ValueError("--claude-model is required for the OpenCode baseline")
        container_env.update(
            {
                "PATCHEVAL_OPENCODE_TOOL_LIMIT": str(agent_tool_limit),
                "PATCHEVAL_OPENCODE_INSTALL_TIMEOUT_S": str(claude_install_timeout_s),
                "PATCHEVAL_OPENCODE_MODEL": claude_model,
                "PATCHEVAL_OPENCODE_GATEWAY_BASE_URL": claude_gateway_base_url,
                "PATCHEVAL_OPENCODE_CONTEXT_LIMIT": str(opencode_context_limit),
                "PATCHEVAL_OPENCODE_OUTPUT_LIMIT": str(opencode_output_limit),
            }
        )
    elif baseline == "pi":
        if not claude_gateway_base_url:
            raise ValueError("--claude-gateway-base-url is required for the pi baseline")
        if not claude_model:
            raise ValueError("--claude-model is required for the pi baseline")
        container_env.update(
            {
                "PATCHEVAL_PI_TOOL_LIMIT": str(agent_tool_limit),
                "PATCHEVAL_PI_MODEL": claude_model,
                "PATCHEVAL_PI_GATEWAY_BASE_URL": claude_gateway_base_url,
                "PATCHEVAL_PI_CONTEXT_LIMIT": str(opencode_context_limit),
                "PATCHEVAL_PI_OUTPUT_LIMIT": str(opencode_output_limit),
            }
        )
    if http_proxy:
        container_env.update(
            {
                "HTTP_PROXY": http_proxy,
                "HTTPS_PROXY": http_proxy,
                "http_proxy": http_proxy,
                "https_proxy": http_proxy,
            }
        )

    common_agent: dict[str, Any]
    if mode == "sandbox":
        root = Path(__file__).resolve().parents[2]
        files = {
            "sandbox_runner.py": root / "env/patcheval/sandbox_runner.py",
            "pi_runner.py": root / "env/patcheval/pi_runner.py",
            "opencode_runner.py": root / "env/patcheval/opencode_runner.py",
            "opencode_proxy_agent.py": root / "env/patcheval/opencode_proxy_agent.py",
            "harbor_runner.py": root / "env/harbor/runner.py",
            "bundle_materializer.py": root / "env/harbor/bundle_materializer.py",
            "image_archive_loader.py": root / "env/tmax/image_archive_loader.py",
            "patcheval_official_evaluation.py": root / "env/patcheval/PatchEval/patcheval/evaluation/run_evaluation.py",
        }
        common_agent = {
            "container": {"workdir": "/work", "runner_entrypoint": {
                "source": str(root / "env/patcheval/sandbox_runner.py"),
                "target": "/work/safactory/sandbox_runner.py",
                "command": "/opt/harbor-env/bin/python /work/safactory/sandbox_runner.py"},
                "env": {**container_env, "PYTHONPATH": "/work/safactory",
                        "SAFACTORY_PATCHEVAL_EXECUTION_BACKEND": "patcheval_direct",
                        "SAFACTORY_DOCKER_STORAGE_DRIVER": "vfs",
                        "PATCHEVAL_PI_RUNTIME_ROOT": sandbox_pi_runtime_root,
                        "SAFACTORY_RUNTIME_IMAGE_CACHE_DIR": sandbox_image_cache_dir}},
            "sandbox": {"command_port": 44772, "idle_entrypoint": ["tail", "-f", "/dev/null"],
                "resource": {"cpu": "2", "memory": "4Gi"},
                "extensions": {"runtimeClassName": "sysbox-runc", "fuse": "true"},
                "lifecycle_minutes": 120, "cleanup_on_finish": True,
                "embedded_files": [{"source": str(source), "target": f"/work/safactory/{name}"}
                                   for name, source in files.items()]}}
    elif mode == "rjob":
        # RJob pods cannot reach the k8s-internal docker proxy, and the
        # docker-only host.docker.internal / pod IP are not meaningful from a
        # cluster pod. Proxy clearing + rjob no_proxy apply to ALL baselines.
        # The runner is embedded via base64 for every baseline (rjob mode does
        # not add install_runner_script outputs to volumes).
        rjob_container_env = dict(container_env)
        # RJob does not apply Docker bind-mount volumes (only mount_config/gpfs),
        # so /opt/patcheval would be empty. Point the runner at the official
        # source via its gpfs-accessible path instead.
        rjob_container_env["PATCHEVAL_OFFICIAL_ROOT"] = str(official_runtime_dir)
        rjob_container_env.update(
            {
                "NO_PROXY": rjob_no_proxy,
                "no_proxy": rjob_no_proxy,
                "HTTP_PROXY": "",
                "HTTPS_PROXY": "",
                "http_proxy": "",
                "https_proxy": "",
            }
        )
        if baseline == "openhands":
            # OpenHands runs DinD inside the pod to load CVE images and uses a
            # pre-downloaded openhands binary on shared storage (the curl
            # installer is flaky from pods). The LLM baseline needs neither.
            rjob_container_env.update(
                {
                    "DOCKER_HOST": "unix:///var/run/docker.sock",
                    "DOCKER_TLS_CERTDIR": "",
                    "PATCHEVAL_OPENHANDS_BIN": rjob_openhands_bin,
                }
            )
            # PATCHEVAL_OPENHANDS_GATEWAY_BASE_URL: left commented out by default
            # (the runner prefers the dynamic SAFACTORY_GATEWAY_BASE_URL injected
            # by the launcher). Write it uncommented only if explicitly provided.
            if rjob_gateway_base_url:
                rjob_container_env["PATCHEVAL_OPENHANDS_GATEWAY_BASE_URL"] = rjob_gateway_base_url
        elif baseline == "opencode":
            # OpenCode runs directly in the env container (no DinD sandbox), so
            # it only needs a pre-downloaded binary on shared storage to skip the
            # flaky npm/curl installer from pods. No DOCKER_HOST needed.
            rjob_container_env["PATCHEVAL_OPENCODE_BIN"] = rjob_opencode_bin
            if rjob_gateway_base_url:
                rjob_container_env["PATCHEVAL_OPENCODE_GATEWAY_BASE_URL"] = rjob_gateway_base_url
        elif baseline == "pi":
            # Pi is a Node CLI. The runtime is mounted read-only into each
            # episode so the CVE image does not need npm/network access.
            rjob_container_env["PATCHEVAL_PI_RUNTIME_ROOT"] = rjob_pi_runtime_root
            if rjob_gateway_base_url:
                rjob_container_env["PATCHEVAL_PI_GATEWAY_BASE_URL"] = rjob_gateway_base_url

        rjob_block: dict[str, Any] = {
            "name_prefix": rjob_name_prefix,
            "private_machine": "group",
            "image_pull_policy": "IfNotPresent",
            "no_packaging": True,
            "cleanup_on_finish": True,
            "keep_failed_jobs": False,
            # NOTE: do NOT set preemptible: false — the rjob SDK stringifies the
            # Python bool to "False", which the cluster admission webhook
            # rejects. Omitting the key uses the SDK default (preemptible).
            "privileged": True,
            "resources": {
                "cpu": rjob_cpu,
                "gpu": 0,
                "memory_in_mb": rjob_memory_mb,
                "custom_resources": list(rjob_custom_resources or []),
            },
            "mount_config": list(rjob_mount_config or []),
            "embedded_files": _build_embedded_files(runner_path, baseline),
        }
        common_agent = {
            "container": {
                "workdir": "/workspace",
                "runner_entrypoint": {
                    "source": str(runner_path),
                    "target": "/tmp/safactory-patcheval-runner.py",
                    "command": "python /tmp/safactory-patcheval-runner.py",
                },
                "install_runner_script": True,
                "env": rjob_container_env,
                "volumes": [
                    {
                        "source": str(official_runtime_dir),
                        "target": "/opt/patcheval",
                        "read_only": True,
                    }
                ],
                "idle_command": "tail -f /dev/null",
            },
            "rjob": rjob_block,
        }
    else:
        common_agent = {
            "container": {
                "workdir": "/workspace",
                "runner_entrypoint": {
                    "source": str(runner_path),
                    "target": "/tmp/safactory-patcheval-runner.py",
                    "command": "python /tmp/safactory-patcheval-runner.py",
                },
                "install_runner_script": True,
                "env": container_env,
                "extra_args": ["--add-host=host.docker.internal:host-gateway"],
                "volumes": [
                    {
                        "source": str(official_runtime_dir),
                        "target": "/opt/patcheval",
                        "read_only": True,
                    }
                ],
                "idle_command": "tail -f /dev/null",
            }
        }

    missing_archives: list[str] = []
    for record in records:
        cve_id = str(record["cve_id"])
        image = str(record["image_name"]).strip()
        name = env_name(cve_id)
        dataset_filename = f"{cve_id.lower()}.jsonl"
        dataset_path = dataset_dir / dataset_filename
        official_record = official_records.get(cve_id)
        if official_record is None:
            raise ValueError(f"Official PatchEval input.json has no PoC record for {cve_id}")
        task: dict[str, Any] = {
            "cve_id": cve_id,
            "work_dir": str(record["work_dir"]),
            "official_record": official_record,
        }
        if mode == "sandbox":
            task["sandbox_image"] = f"{rjob_registry}/{rjob_registry_ns}/{rjob_repo}:{cve_id.lower()}-latest"
        if baseline in {"claudecode", "openhands", "opencode", "pi"}:
            task.update(
                {
                    "agent_framework": {
                        "claudecode": "claude-code",
                        "openhands": "openhands",
                        "opencode": "opencode",
                        "pi": "pi",
                    }[baseline],
                    "agent_experiment": agent_experiment,
                    "problem_statement": str(record["problem_statement"]),
                }
            )
        else:
            task.update({"setting": setting, "prompt_template": prompt_template})
        dataset_path.write_text(json.dumps(task, ensure_ascii=False) + "\n", encoding="utf-8")

        env_params: dict[str, Any] = {
            "task_family": "patcheval",
            "rule_evaluator_timeout_s": evaluation_timeout_s,
            "patcheval_official_root": str(official_root),
            "patcheval_docker_adapter": str(docker_adapter_path),
            "patcheval_image_archive_dir": str(archive_dir or ""),
            "patcheval_http_proxy": http_proxy,
            "patcheval_no_proxy": no_proxy,
            "patcheval_shared_tmp": shared_tmp,
        }
        if mode == "sandbox":
            env_params["patcheval_runtime"] = "sandbox"
            env_params["execution_backend"] = "patcheval_direct"
        if mode == "rjob":
            # RJob pods cannot reach the k8s-internal docker proxy, and the
            # docker-only host.docker.internal / pod IP are not meaningful
            # from a cluster pod. Mirror the hand-written rjob sample.
            env_params["patcheval_http_proxy"] = ""
            env_params["patcheval_no_proxy"] = rjob_no_proxy
            if rjob_results_root:
                env_params["safactory_results_root"] = rjob_results_root
            else:
                # Default to the SAfactory repo's results dir (this file lives at
                # <repo>/env/patcheval/generate_full_config.py).
                repo_root = Path(__file__).resolve().parents[2]
                env_params["safactory_results_root"] = str(repo_root / "results")
        environments.append(
            {
                "env_name": name,
                "env_image": (
                    # RJob pods pull from the internal registry (the tag pushed by
                    # push_patcheval_images.sh), not the ghcr.io path the docker
                    # mode loads from the local tar archive.
                    f"{rjob_registry}/{rjob_registry_ns}/{rjob_repo}:{cve_id.lower()}-latest"
                    if mode == "rjob"
                    else "registry.h.pjlab.org.cn/ailab-evobox-evobox_cpu/benches:safactory-harbor-runtime-v0.23.0"
                    if mode == "sandbox"
                    else image
                ),
                "env_num": 1,
                "dataset": f"./datasets/{dataset_filename}",
                "dataset_load_mode": "eager",
                "env_params": env_params,
            }
        )
        agents[name] = common_agent
        evaluator_dir = output_dir / name
        evaluator_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rule_evaluator_path, evaluator_dir / "rule_evaluator.py")

        if archive_dir is not None:
            base = archive_dir / archive_name(image)
            candidates = (base, Path(f"{base}.gz"), base.with_suffix(".tgz"))
            if not any(path.is_file() and path.stat().st_size > 0 for path in candidates):
                missing_archives.append(" or ".join(str(path) for path in candidates))

    if missing_archives:
        sample = "\n".join(f"  - {path}" for path in missing_archives[:10])
        suffix = "" if len(missing_archives) <= 10 else f"\n  ... and {len(missing_archives) - 10} more"
        raise FileNotFoundError(f"Missing {len(missing_archives)} image archive(s):\n{sample}{suffix}")

    suffix = f".{mode}" if mode in {"rjob", "sandbox"} else ""
    config_name = f"patcheval_config{suffix}.yaml"
    start_name = f"patcheval_start{suffix}.yaml"
    with (output_dir / config_name).open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"environments": environments}, handle, sort_keys=False, allow_unicode=True)
    with (output_dir / start_name).open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"agents": agents}, handle, sort_keys=False, allow_unicode=True)
def main() -> None:
    args = parse_args()
    if args.limit < 0:
        raise SystemExit("--limit must be non-negative")
    if args.evaluation_timeout_s <= 0:
        raise SystemExit("--evaluation-timeout-s must be positive")
    if args.agent_tool_limit <= 0:
        raise SystemExit("--agent-tool-limit must be positive")
    if args.claude_install_timeout_s <= 0:
        raise SystemExit("--claude-install-timeout-s must be positive")
    if args.claude_max_thinking_tokens < 0:
        raise SystemExit("--claude-max-thinking-tokens must be non-negative")
    if args.openhands_install_timeout_s <= 0:
        raise SystemExit("--openhands-install-timeout-s must be positive")
    if args.baseline == "llm":
        default_dataset = DEFAULT_LLM_DATASET
    elif args.baseline in ("claudecode", "opencode", "pi"):
        default_dataset = DEFAULT_CLAUDECODE_DATASET
    else:
        default_dataset = DEFAULT_OPENHANDS_DATASET
    dataset = (args.dataset or default_dataset).expanduser().resolve()
    official_dataset = args.official_dataset.expanduser().resolve()
    official_runtime_dir = args.official_runtime_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    archive_dir = args.archive_dir.expanduser().resolve() if args.archive_dir else None
    if archive_dir is not None and not archive_dir.is_dir():
        raise SystemExit(f"Archive directory does not exist: {archive_dir}")
    required_runtime_files: list[Path] = []
    if args.baseline == "claudecode":
        required_runtime_files.append(
            official_runtime_dir / "exp_agent" / "claudecode" / "templates" / "default.md"
        )
    elif args.baseline == "llm":
        required_runtime_files.extend(
            [
                official_runtime_dir / "exp_llm" / "helper" / "llm_suite.py",
                official_runtime_dir / "exp_llm" / "helper" / "func_replacer.py",
                official_runtime_dir / "exp_llm" / "helper" / "__init__.py",
            ]
        )
    missing_runtime_files = [path for path in required_runtime_files if not path.is_file()]
    if missing_runtime_files:
        missing = "\n".join(f"  - {path}" for path in missing_runtime_files)
        raise SystemExit(f"Official PatchEval runtime is incomplete:\n{missing}")

    records = load_records(dataset, args.limit)
    official_records = load_official_records(official_dataset)
    prompt_template = (
        SETTING_TEMPLATES[str(args.setting)].read_text(encoding="utf-8")
        if args.baseline == "llm"
        else ""
    )
    write_configs(
        records,
        official_records,
        str(args.baseline),
        str(args.setting),
        prompt_template,
        str(args.agent_experiment),
        output_dir,
        archive_dir,
        str(args.http_proxy).strip(),
        str(args.no_proxy).strip(),
        float(args.evaluation_timeout_s),
        str(args.shared_tmp).strip(),
        official_runtime_dir,
        int(args.agent_tool_limit),
        float(args.claude_install_timeout_s),
        str(args.claude_gateway_base_url).strip(),
        str(args.claude_model).strip(),
        int(args.claude_max_thinking_tokens),
        float(args.openhands_install_timeout_s),
        mode=str(args.mode),
        rjob_name_prefix=str(args.rjob_name_prefix),
        rjob_registry=str(args.rjob_registry),
        rjob_registry_ns=str(args.rjob_registry_ns),
        rjob_repo=str(args.rjob_repo),
        rjob_openhands_bin=str(args.rjob_openhands_bin),
        rjob_opencode_bin=str(args.rjob_opencode_bin),
        rjob_pi_runtime_root=str(args.rjob_pi_runtime_root),
        rjob_results_root=str(args.rjob_results_root).strip(),
        rjob_no_proxy=str(args.rjob_no_proxy).strip(),
        rjob_mount_config=list(args.rjob_mount_config or []),
        rjob_cpu=int(args.rjob_cpu),
        rjob_memory_mb=int(args.rjob_memory_mb),
        rjob_custom_resources=list(args.rjob_custom_resources or []),
        rjob_gateway_base_url=str(args.rjob_gateway_base_url).strip(),
        opencode_context_limit=int(args.opencode_context_limit),
        opencode_output_limit=int(args.opencode_output_limit),
        sandbox_pi_runtime_root=str(args.sandbox_pi_runtime_root),
        sandbox_image_cache_dir=str(args.sandbox_image_cache_dir),
    )
    print(
        f"Generated PatchEval {args.baseline} ({args.mode}) configuration "
        f"for {len(records)} task(s) in {output_dir}"
    )


if __name__ == "__main__":
    main()
