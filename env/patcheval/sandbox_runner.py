#!/usr/bin/env python3
"""Direct PatchEval execution: AFS image -> Pi -> fresh official verifier.

Like swe_direct, retain the CPU Sandbox and nested Docker but never invoke
Harbor trials, image builds, commits, or Compose. Only the patch reaches the
official verifier; the agent container is removed before verification.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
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


def _timeout(params, name, default):
    raw = params.get(name)
    value = float(default if raw is None else raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


class DirectPatchEvalEpisode:
    def __init__(self, request):
        self.request = request
        self.params = request.get("env_params", {})
        self.session = str(request["session_id"])
        self.root = Path(os.environ["SAFACTORY_RESULT_PATH"]).parent / "patcheval-direct"
        self.root.mkdir(parents=True, exist_ok=True)
        self.stage = "resolve"
        self.timings = {}
        self.started = time.monotonic()
        self.deadline = self.started + _timeout(self.params, "timeout_s", 7200)
        self.phase_deadline = self.deadline
        self.start_timeout = _timeout(self.params, "environment_start_timeout_s", 1800)
        self.oracle_timeout = _timeout(self.params, "verifier_timeout_s", 1800)
        token = uuid.uuid4().hex
        self.agent_name = f"patcheval-direct-agent-{token}"
        self.verifier_prefix = f"patcheval-direct-verifier-{token}"
        self.agent_owned = False
        self.verifier_owned = False
        self.daemon = NestedDocker()
        self.driver = None
        self.sequence = 0

    def remaining(self, limit=None):
        remaining = min(self.deadline, self.phase_deadline) - time.monotonic()
        if limit is not None:
            remaining = min(remaining, limit)
        if remaining <= 0:
            raise TimeoutError(f"{self.stage}: deadline exceeded")
        return remaining

    def event(self, event, **values):
        entry = {"timestamp": time.time(), "session_id": self.session,
                 "stage": self.stage, "event": event, **values}
        with (self.root / "phases.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
        print("PATCHEVAL_DIRECT_PHASE " + json.dumps(entry), flush=True)

    @contextmanager
    def phase(self, name, timeout=None):
        self.stage = name
        started = time.monotonic()
        previous = self.phase_deadline
        self.phase_deadline = min(self.deadline, started + timeout) if timeout else self.deadline
        self.event("start")
        try:
            self.remaining()
            yield
            self.remaining()
        except BaseException as error:
            self.event("error", error_type=type(error).__name__)
            raise
        finally:
            elapsed = round((time.monotonic() - started) * 1000, 3)
            self.timings[name] = elapsed
            self.event("end", duration_ms=elapsed)
            self.phase_deadline = previous

    def command(self, args, *, env=None, input=None, timeout=120):
        self.sequence += 1
        log = self.root / f"{self.sequence:04d}-{self.stage}.log"
        try:
            completed = subprocess.run(
                args, env=env, input=input, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, timeout=self.remaining(timeout), check=False,
            )
        except subprocess.TimeoutExpired as error:
            # Do not include command arguments: they may contain Gateway credentials.
            log.write_text(str(error.stdout or "") + str(error.stderr or ""), encoding="utf-8")
            raise TimeoutError(f"{self.stage}: command timed out; see {log}") from None
        log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(f"{self.stage}: command exited {completed.returncode}; see {log}")
        return completed.stdout

    def docker(self, *args, **kwargs):
        return self.command(["docker", *args], env=self.daemon.env, **kwargs)

    def remove_agent(self):
        if self.agent_owned:
            # Bypass episode deadlines for cleanup, including timed-out docker exec.
            completed = subprocess.run(
                ["docker", "rm", "-f", self.agent_name], env=self.daemon.env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False,
            )
            if completed.returncode:
                raise RuntimeError("could not remove owned Pi container")
            self.agent_owned = False

    def cleanup(self):
        try:
            self.remove_agent()
        except Exception as error:
            self.event("cleanup_error", role="agent", error_type=type(error).__name__)
        if self.verifier_owned:
            # The unmodified official evaluator chooses a random suffix. Only
            # enumerate this episode's unique prefix, never other task containers.
            try:
                completed = subprocess.run(
                    ["docker", "ps", "-aq", "--filter", f"name=^/{self.verifier_prefix}_"],
                    env=self.daemon.env, capture_output=True, text=True, timeout=30, check=True,
                )
                for container in completed.stdout.split():
                    subprocess.run(["docker", "rm", "-f", container], env=self.daemon.env,
                                   capture_output=True, timeout=30, check=True)
            except Exception as error:
                self.event("cleanup_error", role="verifier", error_type=type(error).__name__)
        self.daemon.cleanup()

    def execute(self, temporary):
        dataset = self.params["dataset"]
        cve = str(dataset["cve_id"]).upper()
        if not re.fullmatch(r"CVE-\d{4}-\d+", cve):
            raise ValueError("invalid CVE id")
        backend = self.params.get("execution_backend") or os.environ.get(
            "SAFACTORY_PATCHEVAL_EXECUTION_BACKEND", "patcheval_direct"
        )
        if backend != "patcheval_direct":
            raise ValueError(f"unsupported PatchEval execution backend: {backend!r}")
        image = str(dataset["sandbox_image"])
        if not image.endswith(f":{cve.lower()}-latest"):
            raise ValueError("CVE image tag does not match task")
        language = str(dataset["official_record"]["programming_language"])
        with self.phase("runtime", 300):
            runtime = Path(os.environ["PATCHEVAL_PI_RUNTIME_ROOT"])
            if runtime.is_file() and runtime.name.endswith(".tar.gz"):
                self.command(["tar", "-xzf", str(runtime), "--no-same-owner", "-C", str(temporary)],
                             timeout=300)
                runtime = temporary
            if not (runtime / "bin/node").is_file() or not (runtime / "bin/pi").is_file():
                raise RuntimeError(f"Pi runtime is missing on Sandbox AFS: {runtime}")
        result_path = Path(os.environ["SAFACTORY_RESULT_PATH"])
        spec = RunSpec(self.session, cve, None, "", "pi", None, None, "reward", 7200,
                       result_path, result_path.parent, "patcheval")
        with self.phase("dockerd_start", self.start_timeout):
            self.driver = self.daemon.start(spec)
        with self.phase("image_load", self.start_timeout):
            _ensure_cached_image(image, cache_dir=Path(os.environ["SAFACTORY_RUNTIME_IMAGE_CACHE_DIR"]),
                                 env=self.daemon.env, session_id=self.session, pull_retries=1,
                                 wait_timeout_s=self.remaining(), load_only=True)
        with self.phase("agent_start", self.start_timeout):
            self.agent_owned = True  # Track partially failed docker run too.
            self.docker("run", "-d", "-i", "--name", self.agent_name, "--pull=never",
                        "--entrypoint", "/bin/sh", image, "-c", "exec tail -f /dev/null",
                        timeout=self.start_timeout)
            for source, target in [(runtime, "/tmp/pi-runtime"),
                                   (Path("/work/safactory/pi_runner.py"), "/tmp/pi_runner.py"),
                                   (Path("/work/safactory/opencode_runner.py"), "/tmp/opencode_runner.py"),
                                   (Path("/work/safactory/opencode_proxy_agent.py"), "/tmp/opencode_proxy_agent.py")]:
                self.docker("cp", str(source), f"{self.agent_name}:{target}")
        forwarded = {key: value for key, value in os.environ.items()
                     if key.startswith(("PATCHEVAL_PI_", "SAFACTORY_GATEWAY_", "SAFACTORY_NESTED_GATEWAY_"))}
        forwarded["PATCHEVAL_PI_RUNTIME_ROOT"] = "/tmp/pi-runtime"
        args = ["exec", "-i"]
        for key in forwarded:
            args.extend(["-e", key])  # Values travel in the Docker client's env.
        args.extend([self.agent_name, "python3", "/tmp/pi_runner.py"])
        pi_request = dict(self.request)
        pi_timeout = min(_timeout(self.request, "agent_start_timeout_s", 2700), 2700)
        pi_request["agent_start_timeout_s"] = pi_timeout
        with self.phase("agent", pi_timeout + 120):
            output = self.command(["docker", *args], env={**self.daemon.env, **forwarded},
                                  input=json.dumps(pi_request), timeout=pi_timeout + 120)
            result = json.loads(output.strip().splitlines()[-1])
            if result.get("status") != "succeeded":
                raise RuntimeError(f"Pi failed: {result.get('error_text')}")
        with self.phase("agent_remove", 30):
            self.remove_agent()
        metrics = result["metrics"]
        patch = str(metrics.get("patch") or "")
        if patch.strip():
            with self.phase("verifier", self.oracle_timeout):
                self.docker("tag", image, f"ghcr.io/anonymous2578-data/{cve.lower()}:latest")
                self.verifier_owned = True
                # Keep the official evaluator unchanged, but bound SDK hangs in
                # a separate process and recover its owned containers on timeout.
                output = self.command(
                    [sys.executable, str(Path(__file__).resolve()), "--oracle"], env=self.daemon.env,
                    input=json.dumps({"cve": cve, "patch": patch, "language": language,
                                      "test_name": self.verifier_prefix}), timeout=self.oracle_timeout,
                )
                metrics.update(json.loads(output.strip().splitlines()[-1]))
        metrics["oracle_completed"] = True
        return result

    def run(self):
        try:
            with tempfile.TemporaryDirectory(prefix="patcheval-pi-runtime-") as temporary:
                result = self.execute(Path(temporary))
        except Exception as error:
            truncated = isinstance(error, (TimeoutError, subprocess.TimeoutExpired))
            result = {"session_id": self.session, "status": "truncated" if truncated else "failed",
                      "total_reward": 0, "step_count": 0, "terminated": not truncated,
                      "truncated": truncated, "error_text": str(error),
                      "metrics": {"bench": "patcheval", "infrastructure_error": True}}
        finally:
            self.cleanup()
        result["metrics"].update(
            execution_backend="patcheval_direct", phase_durations_ms=self.timings,
            last_phase=self.stage, phase_log_path=str(self.root / "phases.jsonl"),
            docker_driver=self.driver, duration_ms=round((time.monotonic() - self.started) * 1000, 3),
        )
        return result


def run(request):
    return DirectPatchEvalEpisode(request).run()


def _oracle_main():
    _enable_offline_python_dependencies()
    from patcheval_official_evaluation import Evaluation

    request = json.loads(sys.stdin.read())
    poc, poc_log, unit, unit_log, validation = Evaluation(
        logger=logging.getLogger("patcheval.sandbox"), cve=request["cve"]
    ).run_evaluation(request["cve"], request["patch"], request["language"], request["test_name"], [])
    if poc is None or (poc is True and unit is None):
        raise RuntimeError(f"PatchEval oracle infrastructure failed: {poc_log} {unit_log}")
    print(json.dumps({"poc_passed": poc, "unit_tests_passed": unit,
                      "strict_success": validation == "Repair Success",
                      "validation_type": validation, "poc_log": str(poc_log or "")[-16000:],
                      "unit_test_log": str(unit_log or "")[-16000:]}), flush=True)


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
    if sys.argv[1:] == ["--oracle"]:
        _oracle_main()
    else:
        main()
