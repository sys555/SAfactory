import json
import os
import subprocess
import sys
import threading
import types
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
PATCH_ROOT = ROOT / "env" / "patcheval"


def _import_sandbox_runner(monkeypatch):
    harbor = types.ModuleType("harbor_runner")
    harbor.NestedDocker = object
    harbor.RunSpec = object
    image_loader = types.ModuleType("image_archive_loader")
    image_loader._ensure_cached_image = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "harbor_runner", harbor)
    monkeypatch.setitem(sys.modules, "image_archive_loader", image_loader)
    monkeypatch.delitem(sys.modules, "sandbox_runner", raising=False)
    sys.path.insert(0, str(PATCH_ROOT))
    import sandbox_runner

    return sandbox_runner


def test_pi_runner_generates_patch(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "value.txt").write_text("old\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)

    runtime = tmp_path / "runtime" / "bin"
    runtime.mkdir(parents=True)
    (runtime / "pi").write_text("placeholder")
    node = runtime / "node"
    node.write_text("#!/bin/sh\nprintf 'new\\n' > value.txt\nprintf '%s\\n' '{\"type\":\"tool_execution_start\"}' '{\"type\":\"tool_execution_end\"}'\n")
    node.chmod(0o755)
    result_path = tmp_path / "result.json"
    request = {"session_id": "session-1", "agent_start_timeout_s": 10,
               "env_params": {"dataset": {"cve_id": "CVE-1", "work_dir": str(repo),
                                             "problem_statement": "Fix the value."}}}
    env = os.environ.copy()
    env.update({"SAFACTORY_START_REQUEST_JSON": json.dumps(request),
                "SAFACTORY_RESULT_PATH": str(result_path),
                "SAFACTORY_GATEWAY_SESSION_URL_CONTAINER": "http://gateway/v1/sessions/session-1",
                "PATCHEVAL_PI_RUNTIME_ROOT": str(runtime.parent), "PATCHEVAL_PI_MODEL": "test-model",
                "PATCHEVAL_PI_TOOL_LIMIT": "10"})
    run = subprocess.run([sys.executable, str(PATCH_ROOT / "pi_runner.py")], env=env,
                         cwd=repo, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    result = json.loads(result_path.read_text())
    assert result["status"] == "succeeded"
    assert result["metrics"]["agent_framework"] == "pi"
    assert result["metrics"]["tool_calls"] == 1
    assert "+new" in result["metrics"]["patch"]


def test_generator_writes_pi_rjob_config(tmp_path):
    sys.path.insert(0, str(PATCH_ROOT))
    import generate_full_config as generator

    output = tmp_path / "generated"
    generator.write_configs(
        [{"cve_id": "CVE-1", "image_name": "ghcr.io/example/cve-1:latest",
          "work_dir": "/workspace/repo", "problem_statement": "Fix it."}],
        {"CVE-1": {"cve_id": "CVE-1", "is_poc": True}}, "pi", "s1.1", "", "exp1",
        output, None, "", "localhost", 60, "", tmp_path, 7, 60,
        "http://gateway/v1/sessions", "test-model", 0, 60, mode="rjob",
        rjob_pi_runtime_root="/shared/pi-runtime")
    start = yaml.safe_load((output / "patcheval_start.rjob.yaml").read_text())
    agent = next(iter(start["agents"].values()))
    assert Path(agent["container"]["runner_entrypoint"]["source"]).name == "pi_runner.py"
    assert agent["container"]["env"]["PATCHEVAL_PI_RUNTIME_ROOT"] == "/shared/pi-runtime"
    assert agent["container"]["env"]["PATCHEVAL_PI_TOOL_LIMIT"] == "7"
    embedded = {Path(item["source"]).name for item in agent["rjob"]["embedded_files"]}
    assert {"pi_runner.py", "opencode_runner.py", "opencode_proxy_agent.py"} <= embedded


def test_pi_timeout_and_model_error(tmp_path, monkeypatch):
    sys.path.insert(0, str(PATCH_ROOT))
    import pi_runner

    runtime = tmp_path / "runtime" / "bin"
    runtime.mkdir(parents=True)
    (runtime / "pi").write_text("placeholder")
    node = runtime / "node"
    monkeypatch.setenv("PATCHEVAL_PI_RUNTIME_ROOT", str(runtime.parent))
    monkeypatch.setenv("PATCHEVAL_PI_MODEL", "test-model")
    monkeypatch.setenv("SAFACTORY_GATEWAY_SESSION_URL_CONTAINER", "http://gateway/v1/sessions/one")

    node.write_text("#!/bin/sh\nsleep 10\n")
    node.chmod(0o755)
    execution = pi_runner._run_pi(tmp_path, "CVE-1", "Fix it.", 0.1, 10)
    assert execution["timed_out"]

    node.write_text("#!/bin/sh\nprintf '%s\\n' '{\"type\":\"message_end\",\"message\":{\"stopReason\":\"error\",\"errorMessage\":\"bad gateway\"}}'\n")
    execution = pi_runner._run_pi(tmp_path, "CVE-1", "Fix it.", 5, 10)
    assert execution["agent_error"] == "bad gateway"


def test_sandbox_runner_loads_offline_python_dependencies(tmp_path, monkeypatch):
    sandbox_runner = _import_sandbox_runner(monkeypatch)

    bundle = tmp_path / "deps.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("docker/__init__.py", '__version__ = "7.1.0"\n')
        archive.writestr("websocket/__init__.py", '__version__ = "1.8.0"\n')
    monkeypatch.setenv("PATCHEVAL_PYTHON_DEPS_BUNDLE", str(bundle))
    monkeypatch.delitem(sys.modules, "docker", raising=False)
    monkeypatch.delitem(sys.modules, "websocket", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    assert sandbox_runner._enable_offline_python_dependencies() == bundle


def test_sandbox_runner_requires_offline_python_dependencies(tmp_path, monkeypatch):
    sandbox_runner = _import_sandbox_runner(monkeypatch)

    missing = tmp_path / "missing.zip"
    monkeypatch.setenv("PATCHEVAL_PYTHON_DEPS_BUNDLE", str(missing))

    with pytest.raises(RuntimeError, match="dependency bundle is missing"):
        sandbox_runner._enable_offline_python_dependencies()


def test_real_pi_gateway_smoke(tmp_path, monkeypatch):
    runtime = os.environ.get("PATCHEVAL_TEST_PI_RUNTIME")
    if not runtime:
        pytest.skip("set PATCHEVAL_TEST_PI_RUNTIME to run the real Pi CLI smoke test")
    sys.path.insert(0, str(PATCH_ROOT))
    import pi_runner

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in [
                {"id": "x", "object": "chat.completion.chunk", "model": "test-model",
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done."}, "finish_reason": None}]},
                {"id": "x", "object": "chat.completion.chunk", "model": "test-model",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]:
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("PATCHEVAL_PI_RUNTIME_ROOT", runtime)
    monkeypatch.setenv("PATCHEVAL_PI_MODEL", "test-model")
    monkeypatch.setenv("SAFACTORY_GATEWAY_SESSION_URL_CONTAINER", f"http://127.0.0.1:{server.server_port}/v1/sessions/one")
    try:
        execution = pi_runner._run_pi(tmp_path, "CVE-1", "Fix it.", 20, 10)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
    assert execution["exit_code"] == 0, execution["output"]
    assert not execution["agent_error"], execution["output"]
    assert requests[0][0] == "/v1/sessions/one/chat/completions"
    assert requests[0][1]["model"] == "test-model"
    assert requests[0][1]["tools"]
