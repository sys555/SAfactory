#!/usr/bin/env python3
"""SAfactory adapter for the OpenCode CLI PatchEval baseline.

Follows the SaFactory_0911/env/livecvebench opencode接入方式:
- Uses OPENCODE_CONFIG_CONTENT env var (in addition to config file)
- Config includes limit field (context/output) and top-level model field
- Prefers SAFACTORY_GATEWAY_SESSION_URL_CONTAINER for gateway URL
"""
from __future__ import annotations
import json, os, queue, shutil, subprocess, sys, threading, time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Import shared helpers from opencode_proxy_agent.py (same directory)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from opencode_proxy_agent import (
    build_opencode_config, build_opencode_config_content, resolve_gateway_url,
)

DEFAULT_TIMEOUT_S = 2700.0
DEFAULT_INSTALL_TIMEOUT_S = 900.0
DEFAULT_TOOL_LIMIT = 100
DEFAULT_CONTEXT_LIMIT = 131072
DEFAULT_OUTPUT_LIMIT = 32768
MAX_LOG_CHARS = 32_000
_PROVIDER_ID = "safactory"
_LOG_FILE = None


def _log(msg: str) -> None:
    if _LOG_FILE is None:
        return
    try:
        _LOG_FILE.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
        _LOG_FILE.flush()
    except Exception:
        pass


def _open_log(session_id: str):
    global _LOG_FILE
    candidates = []
    result_path = os.environ.get("SAFACTORY_RESULT_PATH", "")
    if result_path:
        candidates.append(os.path.join(os.path.dirname(result_path), "opencode.log"))
    subdir = os.environ.get("SAFACTORY_OUTPUT_SUBDIR", "")
    if subdir:
        candidates.append(os.path.join(subdir, "opencode.log"))
    candidates.append(f"/tmp/opencode-{session_id}.log")
    for path in candidates:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            f = open(path, "a", buffering=1)
            _LOG_FILE = f
            _log(f"===== opencode_runner start session={session_id} pid={os.getpid()} =====")
            return
        except Exception:
            continue


def main() -> int:
    started_at = time.perf_counter()
    request = _read_request()
    session_id = _required_text(request.get("session_id"), "session_id")
    _open_log(session_id)
    cve_id = ""
    try:
        env_params = request.get("env_params") if isinstance(request.get("env_params"), dict) else {}
        dataset = env_params.get("dataset") if isinstance(env_params.get("dataset"), dict) else {}
        cve_id = _required_text(dataset.get("cve_id"), "cve_id").upper()
        work_dir = Path(_required_text(dataset.get("work_dir"), "work_dir"))
        problem_statement = _required_text(dataset.get("problem_statement"), "problem_statement")
        if not work_dir.is_dir():
            raise RuntimeError(f"PatchEval work directory does not exist: {work_dir}")
        _hide_evaluation_artifacts()
        _prepare_repository(work_dir)
        timeout_s = _positive_float(request.get("agent_start_timeout_s"), DEFAULT_TIMEOUT_S)
        install_timeout_s = _positive_float(
            os.environ.get("PATCHEVAL_OPENCODE_INSTALL_TIMEOUT_S"), DEFAULT_INSTALL_TIMEOUT_S)
        tool_limit = _positive_int(os.environ.get("PATCHEVAL_OPENCODE_TOOL_LIMIT"), DEFAULT_TOOL_LIMIT)
        opencode_path = _ensure_opencode(install_timeout_s)
        # Config is written inside _run_opencode (also sets OPENCODE_CONFIG_CONTENT env var)
        execution = _run_opencode(
            opencode_path=opencode_path, work_dir=work_dir, session_id=session_id,
            cve_id=cve_id, problem_statement=problem_statement,
            timeout_s=timeout_s, tool_limit=tool_limit)
        patch, patch_source = _extract_patch(work_dir)
        _write_result({
            "session_id": session_id, "status": "succeeded", "total_reward": 0.0,
            "step_count": max(1, execution["tool_calls"]), "terminated": True,
            "truncated": execution["timed_out"] or execution["tool_limit_reached"],
            "error_text": None if patch.strip() else "OpenCode did not generate a patch",
            "metrics": {
                "bench": "patcheval", "protocol": "opencode_cli_run", "setting": "agent-exp1",
                "agent_framework": "opencode", "cve_id": cve_id,
                "patch": patch, "patch_generated": bool(patch.strip()),
                "patch_source": patch_source, "tool_calls": execution["tool_calls"],
                "tool_limit": tool_limit, "tool_limit_reached": execution["tool_limit_reached"],
                "opencode_exit_code": execution["exit_code"],
                "opencode_timed_out": execution["timed_out"],
                "opencode_log": _trim_log(execution["output"]),
                "duration_ms": round((time.perf_counter() - started_at) * 1000, 3)}})
    except Exception as exc:
        _write_result({
            "session_id": session_id, "status": "failed", "total_reward": 0.0,
            "step_count": 0, "terminated": True,
            "truncated": isinstance(exc, subprocess.TimeoutExpired),
            "error_text": str(exc),
            "metrics": {"bench": "patcheval", "protocol": "opencode_cli_run",
                "agent_framework": "opencode", "cve_id": cve_id or None,
                "patch": "", "infrastructure_error": True,
                "duration_ms": round((time.perf_counter() - started_at) * 1000, 3)}})
    return 0


def _ensure_opencode(timeout_s: float) -> str:
    _log("ensure_opencode: step 1) PATCHEVAL_OPENCODE_BIN override")
    override = os.environ.get("PATCHEVAL_OPENCODE_BIN", "").strip()
    if override and Path(override).is_file() and os.access(override, os.X_OK):
        _log(f"ensure_opencode: using override {override}")
        return override
    _log("ensure_opencode: step 2) which opencode")
    existing = shutil.which("opencode")
    if existing:
        _log(f"ensure_opencode: using PATH binary {existing}")
        return existing
    if shutil.which("npm"):
        _log("ensure_opencode: step 3) npm install -g opencode-ai")
        try:
            _run_streamed(["npm", "install", "-g", "opencode-ai"], timeout_s)
        except Exception as exc:
            _log(f"ensure_opencode: npm install raised {exc!r}")
        found = shutil.which("opencode")
        if found:
            _log(f"ensure_opencode: using npm binary {found}")
            return found
    _log("ensure_opencode: step 4) curl opencode.ai/install installer")
    script = Path("/tmp/install-opencode.sh")
    _run_streamed(["curl", "-fsSL", "https://opencode.ai/install", "-o", str(script)], timeout_s)
    env = os.environ.copy()
    install_rc, install_out = _run_streamed(["bash", str(script)], timeout_s, env=env)
    _log(f"ensure_opencode: installer exit={install_rc}")
    candidates = (Path("/usr/local/bin/opencode"), Path("/usr/bin/opencode"),
        Path("/root/.local/bin/opencode"), Path.home() / ".local" / "bin" / "opencode",
        Path("/root/.opencode/bin/opencode"))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            _log(f"ensure_opencode: using installer binary {candidate}")
            return str(candidate)
    _log("ensure_opencode: NO binary found after all steps")
    raise RuntimeError(
        "OpenCode installation completed but no executable was found. "
        f"installer exit={install_rc}; output={_trim_log(install_out)}")


def _write_opencode_config(work_dir: Path, session_id: str) -> str:
    """Write opencode config and return the OPENCODE_CONFIG_CONTENT string.

    Follows SaFactory_0911 format: includes top-level model field and
    limit field (context/output) on the model entry. Also sets
    OPENCODE_CONFIG_CONTENT env var for opencode CLI to read.
    """
    route_model = _required_text(
        os.environ.get("PATCHEVAL_OPENCODE_MODEL")
        or os.environ.get("SAFACTORY_ROUTE_MODEL"),
        "PATCHEVAL_OPENCODE_MODEL")
    # Prefer the container-reachable gateway session URL (SaFactory_0911 style)
    gateway_session_url = resolve_gateway_url()
    context_limit = _positive_int(
        os.environ.get("PATCHEVAL_OPENCODE_CONTEXT_LIMIT"), DEFAULT_CONTEXT_LIMIT)
    output_limit = _positive_int(
        os.environ.get("PATCHEVAL_OPENCODE_OUTPUT_LIMIT"), DEFAULT_OUTPUT_LIMIT)
    config = build_opencode_config(
        gateway_session_url=gateway_session_url,
        route_model=route_model,
        context_limit=context_limit,
        output_limit=output_limit)
    config_content = json.dumps(config, ensure_ascii=False)
    # Write to config file (opencode CLI reads ~/.config/opencode/opencode.json)
    home_dir = Path(os.environ.get("OPENCODE_HOME", "/tmp/opencode-home"))
    config_dir = home_dir / ".config" / "opencode"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "opencode.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    _log(f"opencode config file: {config_path}")
    _log(f"opencode gateway URL: {gateway_session_url}")
    _log(f"opencode config content: {config_content[:500]}")
    try:
        (work_dir / ".opencode.json.debug").write_text(
            json.dumps(config, indent=2), encoding="utf-8")
    except Exception:
        pass
    return config_content


def _run_opencode(*, opencode_path, work_dir, session_id, cve_id,
                  problem_statement, timeout_s, tool_limit):
    route_model = _required_text(
        os.environ.get("PATCHEVAL_OPENCODE_MODEL")
        or os.environ.get("SAFACTORY_ROUTE_MODEL"),
        "PATCHEVAL_OPENCODE_MODEL")
    # SaFactory_0911 style: prefer SAFACTORY_GATEWAY_SESSION_URL_CONTAINER
    gateway_session_url = resolve_gateway_url()
    gateway_host = urlsplit(gateway_session_url).hostname or ""
    # Build config content (also writes config file as a side effect)
    config_content = _write_opencode_config(work_dir, session_id)
    task = (
        f"You are fixing {cve_id} in this repository. {problem_statement}\n\n"
        "Work only in the repository. Implement and validate the fix. "
        "Do not inspect or modify PatchEval evaluator scripts, test.patch, "
        "fix.patch, or other benchmark artifacts. "
        "Leave the final code changes in the git working tree.")
    home_dir = Path(os.environ.get("OPENCODE_HOME", "/tmp/opencode-home"))
    env = os.environ.copy()
    env.update({
        "HOME": str(home_dir),
        # SaFactory_0911 style: pass config via env var (opencode CLI reads this)
        "OPENCODE_CONFIG_CONTENT": config_content,
        "OPENCODE_DANGEROUSLY_SKIP_PERMISSIONS": "true",
        "OPENCODE_YOLO": "true",
        "NO_PROXY": _append_no_proxy(env.get("NO_PROXY", ""), gateway_host),
        "no_proxy": _append_no_proxy(env.get("no_proxy", ""), gateway_host)})
    command = [opencode_path, "run", "--model", f"{_PROVIDER_ID}/{route_model}",
        "--format", "json", "--auto", "--dir", str(work_dir), task]
    _log(f"run_opencode: cwd={work_dir} gateway={gateway_session_url} model={route_model}")
    _log(f"run_opencode: cmd={' '.join(command[:8])} ...")
    process = subprocess.Popen(command, cwd=str(work_dir), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert process.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def read_output():
        try:
            for line in process.stdout:
                output_queue.put(line)
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout_s
    output: list[str] = []
    tool_calls = 0
    tool_limit_reached = False
    timed_out = False
    stream_closed = False
    while not stream_closed:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            process.kill()
            break
        try:
            line = output_queue.get(timeout=min(1.0, remaining))
        except queue.Empty:
            if process.poll() is not None:
                break
            continue
        if line is None:
            stream_closed = True
            continue
        output.append(line)
        _log(f"OC| {line.rstrip()}")
        tool_calls += _count_tool_uses(line)
        if tool_calls >= tool_limit:
            tool_limit_reached = True
            process.kill()
            break
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)
    reader.join(timeout=2)
    while True:
        try:
            line = output_queue.get_nowait()
        except queue.Empty:
            break
        if line is not None:
            output.append(line)
    _log(f"run_opencode: exit={process.returncode} timed_out={timed_out} tool_calls={tool_calls}")
    return {"exit_code": process.returncode, "output": "".join(output),
        "tool_calls": tool_calls, "tool_limit_reached": tool_limit_reached,
        "timed_out": timed_out}


def _count_tool_uses(line: str) -> int:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return 0
    etype = event.get("type")
    if etype == "tool":
        return 1
    if etype == "action" and event.get("tool"):
        return 1
    message = event.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, list):
            return sum(1 for block in content
                if isinstance(block, dict) and block.get("type") in ("tool_use", "tool"))
    return 0


def _hide_evaluation_artifacts() -> None:
    secret_dir = Path("/tmp/patcheval-secret")
    secret_dir.mkdir(parents=True, exist_ok=True)
    for patch_path in Path("/workspace").glob("*.patch"):
        if patch_path.name == "test.patch":
            shutil.move(str(patch_path), str(secret_dir / patch_path.name))
        else:
            patch_path.unlink(missing_ok=True)


def _prepare_repository(work_dir: Path) -> None:
    status = _run(["git", "status", "--porcelain"], 60, cwd=work_dir, check=False)
    if status.returncode != 0:
        raise RuntimeError(f"PatchEval work directory is not a git repository: {work_dir}")
    if status.stdout.strip():
        _run(["git", "config", "user.email", "patcheval@example.invalid"], 30, cwd=work_dir)
        _run(["git", "config", "user.name", "PatchEval Baseline"], 30, cwd=work_dir)
        _run(["git", "add", "-A"], 60, cwd=work_dir)
        _run(["git", "commit", "--no-verify", "-m", "PatchEval OpenCode baseline"],
             120, cwd=work_dir, check=False)


def _extract_patch(work_dir: Path) -> tuple[str, str]:
    diff = _run(["git", "diff", "HEAD", "--", "."], 120, cwd=work_dir, check=False)
    return (diff.stdout, "git_diff") if diff.stdout.strip() else ("", "")


def _read_request() -> dict[str, Any]:
    raw = os.environ.get("SAFACTORY_START_REQUEST_JSON") or sys.stdin.read()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("start request must be a JSON object")
    return value


def _write_result(value: dict[str, Any]) -> None:
    text = json.dumps(value, ensure_ascii=False)
    print(text, flush=True)
    result_path = os.environ.get("SAFACTORY_RESULT_PATH")
    if result_path:
        try:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(text)
        except Exception:
            pass


def _run(args, timeout_s, *, cwd=Path("/workspace"), check=True, env=None):
    return subprocess.run(args, cwd=str(cwd), capture_output=True, text=True,
        timeout=max(1.0, timeout_s), check=check, env=env)


def _run_streamed(args, timeout_s, *, cwd=Path("/workspace"), env=None):
    try:
        proc = subprocess.Popen(args, cwd=str(cwd), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    except Exception as exc:
        _log(f"run_streamed: spawn failed {args[0]}: {exc!r}")
        return -1, str(exc)
    parts: list[str] = []
    deadline = time.perf_counter() + timeout_s
    timed_out = False
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if line == "":
            if proc.poll() is not None:
                break
            if time.perf_counter() > deadline:
                timed_out = True
                break
            continue
        parts.append(line)
        _log(f"INSTALL| {line.rstrip()}")
    if timed_out and proc.poll() is None:
        _log(f"run_streamed: TIMEOUT after {timeout_s}s, killing {args[0]}")
        proc.kill()
    try:
        rem = proc.communicate(timeout=10)[0] or ""
    except Exception:
        rem = ""
    if rem:
        parts.append(rem)
    _log(f"run_streamed: {args[0]} exit={proc.returncode} timed_out={timed_out}")
    return proc.returncode, "".join(parts)


def _required_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is required")
    return text


def _positive_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _trim_log(value: str) -> str:
    return str(value or "")[-MAX_LOG_CHARS:]


def _append_no_proxy(current: str, *values: str) -> str:
    parts = [part.strip() for part in current.split(",") if part.strip()]
    for value in values:
        if value not in parts:
            parts.append(value)
    return ",".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
