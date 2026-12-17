from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def direct(monkeypatch):
    # These are the same module paths embedded in the Sandbox, without Harbor
    # being installed or any Docker daemon/model service being required locally.
    for relative in ("env/tmax", "env/harbor", "env/patcheval"):
        monkeypatch.syspath_prepend(str(ROOT / relative))
    from env.tmax import image_archive_loader
    monkeypatch.setitem(sys.modules, "image_archive_loader", image_archive_loader)
    from env.harbor import runner as harbor_runner
    monkeypatch.setitem(sys.modules, "harbor_runner", harbor_runner)
    from env.patcheval import sandbox_runner

    return sandbox_runner


@pytest.fixture
def episode(direct, monkeypatch, tmp_path):
    runtime = tmp_path / "pi-runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "bin/node").touch()
    (runtime / "bin/pi").touch()
    monkeypatch.setenv("PATCHEVAL_PI_RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv("SAFACTORY_RESULT_PATH", str(tmp_path / "result.json"))
    monkeypatch.setenv("SAFACTORY_RUNTIME_IMAGE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SAFACTORY_GATEWAY_SESSION_URL", "http://gateway.example/v1/sessions/fixture")
    events = []

    class Daemon:
        env = dict(os.environ)

        def start(self, spec):
            events.append(("daemon_start", spec))
            return "vfs"

        def cleanup(self):
            events.append(("daemon_cleanup",))

    def cache(image, **kwargs):
        events.append(("image_load", image, kwargs))

    monkeypatch.setattr(direct, "NestedDocker", Daemon)
    monkeypatch.setattr(direct, "_ensure_cached_image", cache)
    request = {
        "session_id": "direct-fixture",
        "env_params": {
            "execution_backend": "patcheval_direct",
            "dataset": {
                "cve_id": "CVE-2020-7764",
                "sandbox_image": "registry.example/patcheval:cve-2020-7764-latest",
                "official_record": {"programming_language": "JavaScript"},
            },
        },
    }
    instance = direct.DirectPatchEvalEpisode(request)
    return instance, events


def docker_boundary(direct, monkeypatch, events, *, patch="fixture patch", fail=None):
    def run(args, **kwargs):
        events.append(("command", args, kwargs))
        stdout = ""
        if "--oracle" in args:
            if fail == "verifier":
                raise subprocess.TimeoutExpired(args, kwargs["timeout"])
            stdout = json.dumps({"poc_passed": True, "unit_tests_passed": True,
                                 "strict_success": True, "validation_type": "Repair Success"})
        elif args[:2] == ["docker", "exec"]:
            if fail == "agent":
                raise subprocess.TimeoutExpired(args, kwargs["timeout"])
            stdout = json.dumps({"session_id": "direct-fixture", "status": "succeeded",
                                 "total_reward": 0, "step_count": 2, "terminated": True,
                                 "truncated": False, "metrics": {"patch": patch}})
        elif args[:2] == ["docker", "ps"]:
            stdout = "owned-verifier-id\n"
        elif args[:2] == ["docker", "run"] and fail == "agent_start":
            return SimpleNamespace(returncode=1, stdout="", stderr="create failed")
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(direct.subprocess, "run", run)


def test_direct_is_offline_and_removes_agent_before_official_oracle(direct, episode, monkeypatch):
    instance, events = episode
    docker_boundary(direct, monkeypatch, events)
    result = instance.run()
    assert result["status"] == "succeeded"
    assert result["metrics"]["strict_success"] is True
    assert result["metrics"]["oracle_completed"] is True
    assert result["metrics"]["execution_backend"] == "patcheval_direct"
    assert set(result["metrics"]["phase_durations_ms"]) == {
        "runtime", "dockerd_start", "image_load", "agent_start", "agent", "agent_remove", "verifier",
    }
    cache_call = next(event for event in events if event[0] == "image_load")
    assert cache_call[2]["load_only"] is True
    commands = [event[1] for event in events if event[0] == "command"]
    created = next(args for args in commands if args[:2] == ["docker", "run"])
    assert "--pull=never" in created
    assert not any(value in created for value in ("-v", "--volume", "--mount"))
    assert not any(args[:2] in (["docker", "build"], ["docker", "commit"],
                               ["docker", "compose"], ["docker", "pull"]) for args in commands)
    removed = commands.index(["docker", "rm", "-f", instance.agent_name])
    oracle = next(i for i, args in enumerate(commands) if "--oracle" in args)
    assert removed < oracle
    payload = json.loads(next(event[2]["input"] for event in events
                              if event[0] == "command" and "--oracle" in event[1]))
    assert payload == {"cve": "CVE-2020-7764", "patch": "fixture patch",
                       "language": "JavaScript", "test_name": instance.verifier_prefix}
    assert events[-1] == ("daemon_cleanup",)


@pytest.mark.parametrize("stage", ["agent_start", "agent", "verifier"])
def test_failure_reports_stage_and_cleans_only_owned_containers(direct, episode, monkeypatch, stage):
    instance, events = episode
    docker_boundary(direct, monkeypatch, events, fail=stage)
    result = instance.run()
    assert result["status"] == ("failed" if stage == "agent_start" else "truncated")
    assert result["metrics"]["last_phase"] == stage
    assert result["metrics"]["infrastructure_error"] is True
    commands = [event[1] for event in events if event[0] == "command"]
    assert ["docker", "rm", "-f", instance.agent_name] in commands
    if stage == "verifier":
        listing = next(args for args in commands if args[:2] == ["docker", "ps"])
        assert listing[-1] == f"name=^/{instance.verifier_prefix}_"
        assert ["docker", "rm", "-f", "owned-verifier-id"] in commands
    else:
        assert not any("--oracle" in args for args in commands)
    assert events[-1] == ("daemon_cleanup",)
    phases = [json.loads(line) for line in (instance.root / "phases.jsonl").read_text().splitlines()]
    assert any(entry["stage"] == stage and entry["event"] == "error" for entry in phases)


def test_empty_patch_keeps_zero_reward_without_starting_verifier(direct, episode, monkeypatch):
    instance, events = episode
    docker_boundary(direct, monkeypatch, events, patch="")
    result = instance.run()
    assert result["status"] == "succeeded"  # Valid agent run, unsuccessful repair.
    assert result["total_reward"] == 0
    assert result["metrics"]["oracle_completed"] is True
    assert not any(event[0] == "command" and "--oracle" in event[1] for event in events)


def test_gateway_credentials_travel_in_environment_not_command(direct, episode, monkeypatch):
    instance, events = episode
    monkeypatch.setenv("SAFACTORY_GATEWAY_API_KEY", "fixture-secret")
    docker_boundary(direct, monkeypatch, events)
    instance.run()
    call = next(event for event in events if event[0] == "command" and event[1][:2] == ["docker", "exec"])
    assert call[2]["env"]["SAFACTORY_GATEWAY_API_KEY"] == "fixture-secret"
    assert "fixture-secret" not in " ".join(call[1])
    assert call[2]["env"]["SAFACTORY_GATEWAY_SESSION_URL"] == "http://gateway.example/v1/sessions/fixture"


def test_start_phase_budget_covers_all_initialization_commands(direct, episode, monkeypatch):
    instance, _ = episode
    clock = [100.0]
    monkeypatch.setattr(direct.time, "monotonic", lambda: clock[0])
    instance.deadline = 200
    with pytest.raises(TimeoutError, match="agent_start"):
        with instance.phase("agent_start", 10):
            clock[0] = 111
            instance.remaining()
    assert instance.timings["agent_start"] == 11000


def test_verifier_process_has_real_timeout(direct, episode):
    instance, _ = episode
    with pytest.raises(TimeoutError, match="verifier"):
        with instance.phase("verifier", 0.1):
            instance.command([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.1)


@pytest.mark.parametrize("poc,unit,validation,raises", [
    (True, True, "Repair Success", False),
    (False, None, "validation_fail", False),
    (True, False, "validation_fail", False),
    (None, None, None, True),
    (True, None, None, True),
])
def test_official_oracle_semantics_are_preserved(direct, monkeypatch, capsys, poc, unit, validation, raises):
    import io

    calls = []

    class Evaluation:
        def __init__(self, **kwargs):
            pass

        def run_evaluation(self, *args):
            calls.append(args)
            return poc, "PoC log", unit, "unit log", validation

    monkeypatch.setattr(direct, "_enable_offline_python_dependencies", lambda: None)
    monkeypatch.setitem(sys.modules, "patcheval_official_evaluation", SimpleNamespace(Evaluation=Evaluation))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({
        "cve": "CVE-2020-7764", "patch": "patch", "language": "JavaScript", "test_name": "owned-verifier",
    })))
    if raises:
        with pytest.raises(RuntimeError, match="infrastructure failed"):
            direct._oracle_main()
    else:
        direct._oracle_main()
        result = json.loads(capsys.readouterr().out)
        assert result["strict_success"] is (poc is True and unit is True)
        assert result["poc_passed"] is poc
        assert result["unit_tests_passed"] is unit
    assert calls == [("CVE-2020-7764", "patch", "JavaScript", "owned-verifier", [])]


def test_generated_and_training_templates_select_direct(tmp_path, monkeypatch):
    from env.patcheval import generate_full_config

    monkeypatch.setattr(sys, "argv", ["generate_full_config.py", "--output-dir", str(tmp_path),
                                     "--baseline", "pi", "--mode", "sandbox", "--limit", "1",
                                     "--claude-gateway-base-url", "http://gateway.example/v1/sessions",
                                     "--claude-model", "fixture-model"])
    generate_full_config.main()
    config = yaml.safe_load((tmp_path / "patcheval_config.sandbox.yaml").read_text())
    assert config["environments"][0]["env_params"]["execution_backend"] == "patcheval_direct"
    for path in (tmp_path / "patcheval_start.sandbox.yaml",
                 ROOT / "rl/examples/patcheval/generated_pi_sandbox_exp1_js77/patcheval_start.sandbox.yaml"):
        start = yaml.safe_load(path.read_text())
        for agent in start["agents"].values():
            assert agent["container"]["env"]["SAFACTORY_PATCHEVAL_EXECUTION_BACKEND"] == "patcheval_direct"
            assert agent["sandbox"]["resource"] == {"cpu": "2", "memory": "4Gi"}
            assert agent["container"]["runner_entrypoint"]["source"].endswith("sandbox_runner.py")


def test_embedded_entrypoint_runs_in_separate_process(tmp_path):
    # Exercise the actual Sandbox module layout, rather than test-process aliases.
    template = ROOT / "rl/examples/patcheval/generated_pi_sandbox_exp1_js77/patcheval_start.sandbox.yaml"
    agent = next(iter(yaml.safe_load(template.read_text())["agents"].values()))
    for embedded in agent["sandbox"]["embedded_files"]:
        shutil.copy2(embedded["source"], tmp_path / Path(embedded["target"]).name)
    result_path = tmp_path / "result.json"
    env = {**os.environ, "SAFACTORY_RESULT_PATH": str(result_path),
           "SAFACTORY_START_REQUEST_JSON": json.dumps({"session_id": "layout-smoke",
                                                       "env_params": {"dataset": {"cve_id": "invalid"}}})}
    completed = subprocess.run([sys.executable, str(tmp_path / "sandbox_runner.py")],
                               env=env, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(result_path.read_text())
    assert result["status"] == "failed"
    assert result["error_text"] == "invalid CVE id"
    assert result["metrics"]["execution_backend"] == "patcheval_direct"
