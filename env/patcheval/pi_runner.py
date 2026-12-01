#!/usr/bin/env python3
"""Run Pi against a PatchEval repository through the SAfactory session gateway."""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from opencode_runner import (
    _append_no_proxy, _extract_patch, _hide_evaluation_artifacts,
    _positive_float, _positive_int, _prepare_repository, _read_request,
    _required_text, _trim_log, _write_result,
)


def _gateway_url() -> str:
    url = _required_text(
        os.environ.get("SAFACTORY_GATEWAY_SESSION_URL_CONTAINER")
        or os.environ.get("SAFACTORY_GATEWAY_SESSION_URL")
        or os.environ.get("SAFACTORY_GATEWAY_BASE_URL")
        or os.environ.get("PATCHEVAL_PI_GATEWAY_BASE_URL"), "gateway URL").rstrip("/")
    host = os.environ.get("SAFACTORY_NESTED_GATEWAY_HOST")
    if host:
        parts = urlsplit(url)
        url = urlunsplit((parts.scheme, f"{host}:{parts.port}" if parts.port else host,
                          parts.path, parts.query, parts.fragment))
    return url


def _run_pi(work_dir: Path, cve_id: str, problem: str, timeout_s: float, tool_limit: int) -> dict:
    root = Path(_required_text(os.environ.get("PATCHEVAL_PI_RUNTIME_ROOT"), "PATCHEVAL_PI_RUNTIME_ROOT"))
    node, pi = root / "bin/node", root / "bin/pi"
    if not node.is_file() or not os.access(node, os.X_OK) or not pi.is_file():
        raise RuntimeError(f"Pi runtime is incomplete at {root}: expected bin/node and bin/pi")
    model = _required_text(os.environ.get("PATCHEVAL_PI_MODEL") or os.environ.get("SAFACTORY_ROUTE_MODEL"), "PATCHEVAL_PI_MODEL")
    gateway = _gateway_url()
    prompt = (f"You are fixing {cve_id} in this repository. {problem}\n\n"
              "Work only in the repository. Implement and validate the fix. "
              "Do not inspect or modify PatchEval evaluator scripts, test.patch, "
              "fix.patch, or other benchmark artifacts. "
              "Leave the final code changes in the git working tree.")
    with tempfile.TemporaryDirectory(prefix="patcheval-pi-") as agent_dir:
        config = {"providers": {"openai": {"baseUrl": gateway, "apiKey": "EMPTY",
                  "api": "openai-completions", "models": [{"id": model,
                  "api": "openai-completions", "contextWindow": _positive_int(
                      os.environ.get("PATCHEVAL_PI_CONTEXT_LIMIT"), 131072),
                  "maxTokens": _positive_int(os.environ.get("PATCHEVAL_PI_OUTPUT_LIMIT"), 32768)}]}}}
        Path(agent_dir, "models.json").write_text(json.dumps(config), encoding="utf-8")
        env = os.environ.copy()
        env.update({"PI_CODING_AGENT_DIR": agent_dir, "PATH": f"{root / 'bin'}:{env.get('PATH', '')}",
                    "NO_PROXY": _append_no_proxy(env.get("NO_PROXY", ""), urlsplit(gateway).hostname or ""),
                    "no_proxy": _append_no_proxy(env.get("no_proxy", ""), urlsplit(gateway).hostname or "")})
        command = [str(node), str(pi), "--mode", "json", "--model", f"openai/{model}",
                   "--no-session", "--no-extensions", "--no-skills", "--no-prompt-templates",
                   "--no-context-files", "--no-mcp", prompt]
        process = subprocess.Popen(command, cwd=str(work_dir), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        lines: queue.Queue = queue.Queue()
        def read_output():
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        output, count, timed_out, limited, agent_error = [], 0, False, False, None
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            try:
                line = lines.get(timeout=min(1.0, remaining))
            except queue.Empty:
                continue
            if line is None:
                break
            output.append(line)
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "tool_execution_end":
                count += 1
                if count >= tool_limit:
                    limited = True
                    break
            message = event.get("message")
            if event.get("type") == "message_end" and isinstance(message, dict) and message.get("stopReason") == "error":
                agent_error = message.get("errorMessage") or "Pi model request failed"
        if timed_out or limited:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        reader.join(timeout=2)
        return {"exit_code": process.returncode, "output": "".join(output), "tool_calls": count,
                "tool_limit_reached": limited, "timed_out": timed_out, "agent_error": agent_error}


def main() -> int:
    started = time.perf_counter()
    request = _read_request()
    session_id = _required_text(request.get("session_id"), "session_id")
    cve_id = ""
    try:
        params = request.get("env_params") if isinstance(request.get("env_params"), dict) else {}
        dataset = params.get("dataset") if isinstance(params.get("dataset"), dict) else {}
        cve_id = _required_text(dataset.get("cve_id"), "cve_id").upper()
        work_dir = Path(_required_text(dataset.get("work_dir"), "work_dir"))
        problem = _required_text(dataset.get("problem_statement"), "problem_statement")
        if not work_dir.is_dir():
            raise RuntimeError(f"PatchEval work directory does not exist: {work_dir}")
        _hide_evaluation_artifacts()
        _prepare_repository(work_dir)
        tool_limit = _positive_int(os.environ.get("PATCHEVAL_PI_TOOL_LIMIT"), 100)
        execution = _run_pi(work_dir, cve_id, problem,
                            _positive_float(request.get("agent_start_timeout_s"), 2700), tool_limit)
        if execution["agent_error"] or (execution["exit_code"] != 0 and not (execution["timed_out"] or execution["tool_limit_reached"])):
            raise RuntimeError(f"Pi failed: {execution['agent_error'] or _trim_log(execution['output'])}")
        patch, source = _extract_patch(work_dir)
        _write_result({"session_id": session_id, "status": "succeeded", "total_reward": 0.0,
                       "step_count": max(1, execution["tool_calls"]), "terminated": True,
                       "truncated": execution["timed_out"] or execution["tool_limit_reached"],
                       "error_text": None if patch.strip() else "Pi did not generate a patch",
                       "metrics": {"bench": "patcheval", "protocol": "pi_cli_run", "setting": "agent-exp1",
                                   "agent_framework": "pi", "cve_id": cve_id, "patch": patch,
                                   "patch_generated": bool(patch.strip()), "patch_source": source,
                                   "tool_calls": execution["tool_calls"], "tool_limit": tool_limit,
                                   "tool_limit_reached": execution["tool_limit_reached"],
                                   "pi_exit_code": execution["exit_code"], "pi_timed_out": execution["timed_out"],
                                   "pi_log": _trim_log(execution["output"]),
                                   "duration_ms": round((time.perf_counter() - started) * 1000, 3)}})
    except Exception as exc:
        _write_result({"session_id": session_id, "status": "failed", "total_reward": 0.0,
                       "step_count": 0, "terminated": True, "truncated": isinstance(exc, subprocess.TimeoutExpired),
                       "error_text": str(exc), "metrics": {"bench": "patcheval", "protocol": "pi_cli_run",
                       "agent_framework": "pi", "cve_id": cve_id or None, "patch": "",
                       "infrastructure_error": True, "duration_ms": round((time.perf_counter() - started) * 1000, 3)}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
