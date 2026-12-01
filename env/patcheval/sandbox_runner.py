#!/usr/bin/env python3
"""Run Pi and the PatchEval oracle in separate nested CVE containers."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from harbor_runner import NestedDocker, RunSpec
from image_archive_loader import _ensure_cached_image
from opencode_runner import _read_request, _write_result


DEFAULT_PYTHON_DEPS_BUNDLE = Path(
    "/sandbox-data/results/"
    "patcheval-python-deps-docker7.1.0-websocket1.8.0.zip"
)


def _enable_offline_python_dependencies() -> Path:
    bundle = Path(
        os.environ.get("PATCHEVAL_PYTHON_DEPS_BUNDLE", str(DEFAULT_PYTHON_DEPS_BUNDLE))
    )
    if not bundle.is_file():
        raise RuntimeError(f"PatchEval offline Python dependency bundle is missing: {bundle}")
    bundle_text = str(bundle)
    if bundle_text not in sys.path:
        sys.path.insert(0, bundle_text)
    try:
        import docker
        import websocket
    except ImportError as exc:
        raise RuntimeError(
            f"PatchEval offline Python dependency bundle is incomplete: {bundle}"
        ) from exc
    if docker.__version__ != "7.1.0" or websocket.__version__ != "1.8.0":
        raise RuntimeError(
            "Unexpected PatchEval offline dependency versions: "
            f"docker={docker.__version__} websocket-client={websocket.__version__}"
        )
    return bundle


def _docker(env, *args, input=None, timeout=1800):
    return subprocess.run(["docker", *args], env=env, input=input, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=timeout).stdout


def run(request):
    with tempfile.TemporaryDirectory(prefix="patcheval-pi-runtime-") as temporary:
        return _run(request, Path(temporary))


def _run(request, temporary):
    session = str(request["session_id"])
    dataset = request["env_params"]["dataset"]
    cve = str(dataset["cve_id"]).upper()
    if not re.fullmatch(r"CVE-\d{4}-\d+", cve):
        raise ValueError("invalid CVE id")
    image = str(dataset["sandbox_image"])
    if not image.endswith(f":{cve.lower()}-latest"):
        raise ValueError("CVE image tag does not match task")
    language = str(dataset["official_record"]["programming_language"])
    runtime = Path(os.environ["PATCHEVAL_PI_RUNTIME_ROOT"])
    if runtime.is_file() and runtime.name.endswith(".tar.gz"):
        subprocess.run(["tar", "-xzf", str(runtime), "--no-same-owner", "-C", str(temporary)],
                       check=True, timeout=300)
        runtime = temporary
    if not (runtime / "bin/node").is_file() or not (runtime / "bin/pi").is_file():
        raise RuntimeError(f"Pi runtime is missing on Sandbox AFS: {runtime}")
    result_path = Path(os.environ["SAFACTORY_RESULT_PATH"])
    spec = RunSpec(session, cve, None, "", "pi", None, None, "reward", 3600,
                   result_path, result_path.parent, "patcheval")
    daemon = NestedDocker()
    container = None
    try:
        daemon.start(spec)
        env = daemon.env
        _ensure_cached_image(image, cache_dir=Path(os.environ["SAFACTORY_RUNTIME_IMAGE_CACHE_DIR"]),
                             env=env, session_id=session, pull_retries=1,
                             wait_timeout_s=1800, load_only=True)
        container = _docker(env, "run", "-d", "-i", "--entrypoint", "/bin/sh", image,
                            "-c", "while :; do sleep 3600; done").strip()
        for source, target in [(runtime, "/tmp/pi-runtime"),
                               (Path("/work/safactory/pi_runner.py"), "/tmp/pi_runner.py"),
                               (Path("/work/safactory/opencode_runner.py"), "/tmp/opencode_runner.py"),
                               (Path("/work/safactory/opencode_proxy_agent.py"), "/tmp/opencode_proxy_agent.py")]:
            _docker(env, "cp", str(source), f"{container}:{target}")
        forwarded = {key: value for key, value in os.environ.items()
                     if key.startswith(("PATCHEVAL_PI_", "SAFACTORY_GATEWAY_", "SAFACTORY_NESTED_GATEWAY_"))}
        forwarded["PATCHEVAL_PI_RUNTIME_ROOT"] = "/tmp/pi-runtime"
        args = ["exec", "-i"]
        for key, value in forwarded.items():
            args.extend(["-e", f"{key}={value}"])
        args.extend([container, "python3", "/tmp/pi_runner.py"])
        pi_request = dict(request)
        pi_request["agent_start_timeout_s"] = min(float(request.get("agent_start_timeout_s") or 2700), 2700)
        output = _docker(env, *args, input=json.dumps(pi_request),
                         timeout=2820)
        result = json.loads(output.strip().splitlines()[-1])
        if result.get("status") != "succeeded":
            raise RuntimeError(f"Pi failed: {result.get('error_text')}")
        metrics = result["metrics"]
        patch = str(metrics.get("patch") or "")
        if patch:
            _enable_offline_python_dependencies()
            from patcheval_official_evaluation import Evaluation
            _docker(env, "tag", image, f"ghcr.io/anonymous2578-data/{cve.lower()}:latest")
            old_host = os.environ.get("DOCKER_HOST")
            os.environ["DOCKER_HOST"] = env["DOCKER_HOST"]
            try:
                poc, poc_log, unit, unit_log, validation = Evaluation(
                    logger=logging.getLogger("patcheval.sandbox"), cve=cve
                ).run_evaluation(cve, patch, language, "safactory", [])
            finally:
                if old_host is None:
                    os.environ.pop("DOCKER_HOST", None)
                else:
                    os.environ["DOCKER_HOST"] = old_host
            if poc is None or (poc is True and unit is None):
                raise RuntimeError(f"PatchEval oracle infrastructure failed: {poc_log} {unit_log}")
            metrics.update(poc_passed=poc, unit_tests_passed=unit,
                           strict_success=validation == "Repair Success",
                           validation_type=validation, poc_log=str(poc_log or "")[-16000:],
                           unit_test_log=str(unit_log or "")[-16000:])
        metrics["oracle_completed"] = True
        return result
    finally:
        if container:
            try:
                _docker(daemon.env, "rm", "-f", container, timeout=30)
            except Exception:
                pass
        daemon.cleanup()


def main():
    request = _read_request()
    try:
        result = run(request)
    except Exception as exc:
        result = {"session_id": request.get("session_id"), "status": "failed", "total_reward": 0,
                  "step_count": 0, "terminated": True, "truncated": False,
                  "error_text": str(exc), "metrics": {"bench": "patcheval", "infrastructure_error": True}}
    _write_result(result)


if __name__ == "__main__":
    main()
