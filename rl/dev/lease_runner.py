#!/usr/bin/env python3
"""Keep one rjob alive and run RL framework tests one after another.

The worker is the rjob main process. It heartbeats a lease on shared storage
and runs commands dropped into its inbox. A test uses the GPU only while that
child process is running. Idle time does not allocate GPU memory.

Anyone who can write the lease directory can execute commands as the job user.
Point --root at a directory only you can write.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=True, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _update_json(
    path: Path,
    lock_path: Path,
    mutator: Callable[[dict[str, Any]], None],
    default: dict[str, Any],
) -> dict[str, Any]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        current = _read_json(path)
        if current is None:
            current = dict(default)
        mutator(current)
        _atomic_json(path, current)
        return dict(current)


class LeaseStore:
    def __init__(self, root: Path, lease_id: str) -> None:
        if not lease_id or "/" in lease_id or lease_id in {".", ".."}:
            raise ValueError(f"invalid lease id: {lease_id!r}")
        self.root = root
        self.lease_id = lease_id
        self.directory = root / lease_id
        self.control_path = self.directory / "control.json"
        self.control_lock = self.directory / "control.lock"
        self.lease_path = self.directory / "lease.json"
        self.worker_lock = self.directory / "worker.lock"
        self.inbox = self.directory / "inbox"
        self.running = self.directory / "running"
        self.results = self.directory / "results"
        self.logs = self.directory / "logs"

    def ensure_dirs(self) -> None:
        for path in (self.inbox, self.running, self.results, self.logs):
            path.mkdir(parents=True, exist_ok=True)

    def update_control(
        self,
        mutator: Callable[[dict[str, Any]], None],
        default: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _update_json(
            self.control_path,
            self.control_lock,
            mutator,
            default
            or {
                "expires_at": time.time(),
                "stop": False,
                "cancel_current": False,
            },
        )

    def read_control(self) -> dict[str, Any]:
        data = _read_json(self.control_path) or {}
        return {
            "expires_at": float(data.get("expires_at") or 0),
            "stop": bool(data.get("stop")),
            "cancel_current": bool(data.get("cancel_current")),
        }

    def write_lease(self, payload: dict[str, Any]) -> None:
        _atomic_json(self.lease_path, payload)

    def read_lease(self) -> dict[str, Any] | None:
        return _read_json(self.lease_path)


def _validate_task(payload: dict[str, Any]) -> None:
    argv = payload.get("argv")
    if (
        not isinstance(argv, list)
        or not argv
        or any(not isinstance(item, str) or "\x00" in item for item in argv)
    ):
        raise ValueError("argv must be a non-empty list of strings")
    cwd = payload.get("cwd")
    if not isinstance(cwd, str) or not cwd:
        raise ValueError("cwd must be a path")
    env = payload.get("env") or {}
    if not isinstance(env, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in env.items()
    ):
        raise ValueError("env must be a string map")
    timeout_s = payload.get("timeout_s")
    if timeout_s is not None and (
        isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a positive number")


def enqueue(
    store: LeaseStore,
    argv: list[str],
    *,
    cwd: str,
    env: dict[str, str] | None = None,
    timeout_s: float | None = None,
    task_id: str | None = None,
) -> str:
    store.ensure_dirs()
    task_id = task_id or uuid.uuid4().hex
    payload: dict[str, Any] = {
        "task_id": task_id,
        "argv": argv,
        "cwd": cwd,
        "env": env or {},
        "timeout_s": timeout_s,
        "created_at": time.time(),
    }
    _validate_task(payload)
    filename = f"{time.time_ns()}_{task_id}.json"
    _atomic_json(store.inbox / filename, payload)
    return task_id


def _result_path(store: LeaseStore, task_id: str) -> Path:
    return store.results / f"{task_id}.json"


def _claim(store: LeaseStore) -> Path | None:
    for path in sorted(store.inbox.glob("*.json")):
        destination = store.running / path.name
        try:
            os.rename(path, destination)
        except FileNotFoundError:
            continue
        return destination
    return None


def _fail_orphans(store: LeaseStore) -> None:
    for path in sorted(store.running.glob("*.json")):
        payload = _read_json(path) or {}
        task_id = str(payload.get("task_id") or path.stem)
        _atomic_json(
            _result_path(store, task_id),
            {
                "task_id": task_id,
                "argv": payload.get("argv") or [],
                "returncode": None,
                "started_at": None,
                "finished_at": time.time(),
                "stdout_path": "",
                "stderr_path": "",
                "error": "worker restarted before the task finished",
            },
        )
        path.unlink(missing_ok=True)


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return


def serve(
    store: LeaseStore,
    *,
    ttl_seconds: float,
    poll_seconds: float = 0.5,
    reset_ttl: bool = False,
) -> int:
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be positive")
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    store.ensure_dirs()
    lock_file = store.worker_lock.open("a+")
    try:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"lease {store.lease_id} already has a worker", file=sys.stderr)
            return 1

        now = time.time()

        def initialize(control: dict[str, Any]) -> None:
            if reset_ttl or "expires_at" not in control:
                control["expires_at"] = now + ttl_seconds
            control.setdefault("stop", False)
            control.setdefault("cancel_current", False)
            control["stop"] = bool(control.get("stop"))
            control["cancel_current"] = bool(control.get("cancel_current"))

        store.update_control(initialize)
        _fail_orphans(store)

        stop_requested = False
        child: subprocess.Popen[bytes] | None = None
        child_meta: dict[str, Any] | None = None
        child_deadline: float | None = None
        cancel_sent_at: float | None = None
        completed = 0
        failed = 0
        exit_reason = "stop"

        def on_signal(signum: int, _frame: object) -> None:
            nonlocal stop_requested, exit_reason
            stop_requested = True
            exit_reason = f"signal:{signum}"
            if child is not None:
                _kill_group(child.pid, signal.SIGTERM)

        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)

        def publish(status: str, current_task_id: str | None) -> None:
            control = store.read_control()
            store.write_lease(
                {
                    "lease_id": store.lease_id,
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "status": status,
                    "started_at": now,
                    "heartbeat_at": time.time(),
                    "expires_at": control["expires_at"],
                    "current_task_id": current_task_id,
                    "completed": completed,
                    "failed": failed,
                    "exit_reason": None if status != "exited" else exit_reason,
                }
            )

        publish("idle", None)
        print(
            f"lease runner ready lease_id={store.lease_id} root={store.directory}",
            flush=True,
        )

        while True:
            control = store.read_control()
            expired = time.time() >= control["expires_at"]
            if expired:
                exit_reason = "expired"
            draining = stop_requested or control["stop"] or expired
            current_task_id = None if child_meta is None else str(child_meta["task_id"])

            if child is not None and child_meta is not None:
                timed_out = child_deadline is not None and time.time() >= child_deadline
                cancel = control["cancel_current"] or timed_out
                if cancel and child.poll() is None:
                    if cancel_sent_at is None:
                        _kill_group(child.pid, signal.SIGTERM)
                        cancel_sent_at = time.time()
                    elif time.time() - cancel_sent_at >= 2:
                        _kill_group(child.pid, signal.SIGKILL)
                returncode = child.poll()
                if returncode is not None:
                    error = None
                    if timed_out:
                        error = "timeout"
                    elif control["cancel_current"] or stop_requested:
                        error = "cancelled"
                    _atomic_json(
                        _result_path(store, str(child_meta["task_id"])),
                        {
                            "task_id": child_meta["task_id"],
                            "argv": child_meta["argv"],
                            "returncode": returncode,
                            "started_at": child_meta["started_at"],
                            "finished_at": time.time(),
                            "stdout_path": child_meta["stdout_path"],
                            "stderr_path": child_meta["stderr_path"],
                            "error": error,
                        },
                    )
                    print(
                        f"task finish id={child_meta['task_id']} rc={returncode} error={error}",
                        flush=True,
                    )
                    if returncode == 0 and error is None:
                        completed += 1
                    else:
                        failed += 1
                    running_path = child_meta.get("running_path")
                    if isinstance(running_path, str):
                        Path(running_path).unlink(missing_ok=True)
                    child = None
                    child_meta = None
                    child_deadline = None
                    cancel_sent_at = None
                    current_task_id = None
                    if control["cancel_current"]:
                        store.update_control(
                            lambda item: item.__setitem__("cancel_current", False)
                        )

            if child is None and not draining:
                claimed = _claim(store)
                if claimed is not None:
                    payload = _read_json(claimed) or {}
                    try:
                        _validate_task(payload)
                        if not Path(str(payload["cwd"])).is_dir():
                            raise ValueError(f"cwd does not exist: {payload['cwd']}")
                        task_env = os.environ.copy()
                        task_env.update(payload.get("env") or {})
                        stdout_path = store.logs / f"{payload['task_id']}.out"
                        stderr_path = store.logs / f"{payload['task_id']}.err"
                        stdout = stdout_path.open("wb")
                        stderr = stderr_path.open("wb")
                        try:
                            child = subprocess.Popen(
                                payload["argv"],
                                cwd=str(payload["cwd"]),
                                env=task_env,
                                stdout=stdout,
                                stderr=stderr,
                                start_new_session=True,
                            )
                        finally:
                            stdout.close()
                            stderr.close()
                        child_meta = {
                            "task_id": payload["task_id"],
                            "argv": payload["argv"],
                            "started_at": time.time(),
                            "stdout_path": str(stdout_path),
                            "stderr_path": str(stderr_path),
                            "running_path": str(claimed),
                        }
                        timeout_s = payload.get("timeout_s")
                        child_deadline = (
                            None if timeout_s is None else time.time() + float(timeout_s)
                        )
                        current_task_id = str(payload["task_id"])
                        print(
                            f"task start id={payload['task_id']} argv={payload['argv']}",
                            flush=True,
                        )
                    except Exception as exc:
                        task_id = str(payload.get("task_id") or claimed.stem)
                        _atomic_json(
                            _result_path(store, task_id),
                            {
                                "task_id": task_id,
                                "argv": payload.get("argv") or [],
                                "returncode": None,
                                "started_at": None,
                                "finished_at": time.time(),
                                "stdout_path": "",
                                "stderr_path": "",
                                "error": str(exc),
                            },
                        )
                        failed += 1
                        claimed.unlink(missing_ok=True)

            status = "running" if child is not None else "draining" if draining else "idle"
            publish(status, current_task_id)
            if child is None and draining:
                break
            time.sleep(poll_seconds)

        publish("exited", None)
        print(
            f"lease runner exit lease_id={store.lease_id} reason={exit_reason}",
            flush=True,
        )
        return 0
    finally:
        lock_file.close()


def _store_from_args(args: argparse.Namespace) -> LeaseStore:
    return LeaseStore(Path(args.root).resolve(), args.lease_id)


def _command_worker(args: argparse.Namespace) -> int:
    return serve(
        _store_from_args(args),
        ttl_seconds=args.ttl_seconds,
        poll_seconds=args.poll_seconds,
        reset_ttl=args.reset_ttl,
    )


def _parse_env(items: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"env must be KEY=VALUE, got {item!r}")
        env[key] = value
    return env


def _command_submit(args: argparse.Namespace) -> int:
    if not args.argv:
        print("submit requires a command after --", file=sys.stderr)
        return 2
    task_id = enqueue(
        _store_from_args(args),
        args.argv,
        cwd=args.cwd or os.getcwd(),
        env=_parse_env(args.env),
        timeout_s=args.timeout_s,
    )
    print(task_id)
    return 0


def _worker_alive(lease: dict[str, Any] | None, stale_seconds: float) -> bool:
    if not lease or lease.get("status") == "exited":
        return False
    heartbeat = lease.get("heartbeat_at")
    if not isinstance(heartbeat, (int, float)):
        return False
    return time.time() - float(heartbeat) <= stale_seconds


def _command_status(args: argparse.Namespace) -> int:
    store = _store_from_args(args)
    lease = store.read_lease()
    control = store.read_control() if store.control_path.exists() else None
    pending = len(list(store.inbox.glob("*.json"))) if store.inbox.exists() else 0
    payload = {
        "lease": lease,
        "control": control,
        "pending": pending,
        "alive": _worker_alive(lease, args.stale_seconds),
    }
    print(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    return 0


def _command_renew(args: argparse.Namespace) -> int:
    store = _store_from_args(args)

    def extend(control: dict[str, Any]) -> None:
        control["expires_at"] = time.time() + args.ttl_seconds
        control["stop"] = False

    updated = store.update_control(extend)
    print(json.dumps({"expires_at": updated["expires_at"]}, sort_keys=True))
    return 0


def _command_stop(args: argparse.Namespace) -> int:
    store = _store_from_args(args)

    def request_stop(control: dict[str, Any]) -> None:
        control["stop"] = True
        if args.terminate_task:
            control["cancel_current"] = True

    store.update_control(request_stop)
    return 0


def _command_cancel(args: argparse.Namespace) -> int:
    store = _store_from_args(args)

    def request_cancel(control: dict[str, Any]) -> None:
        control["cancel_current"] = True

    store.update_control(request_cancel)
    return 0


def _find_result(store: LeaseStore, task_id: str) -> dict[str, Any] | None:
    path = _result_path(store, task_id)
    data = _read_json(path)
    if data is not None:
        return data
    for candidate in store.results.glob("*.json") if store.results.exists() else []:
        payload = _read_json(candidate)
        if payload and payload.get("task_id") == task_id:
            return payload
    return None


def _command_wait(args: argparse.Namespace) -> int:
    store = _store_from_args(args)
    deadline = None if args.timeout_s is None else time.time() + args.timeout_s
    while True:
        result = _find_result(store, args.task_id)
        if result is not None:
            print(json.dumps(result, ensure_ascii=True, sort_keys=True))
            returncode = result.get("returncode")
            if result.get("error") or not isinstance(returncode, int):
                return 1
            return returncode
        if not _worker_alive(store.read_lease(), args.stale_seconds):
            print(f"worker for lease {store.lease_id} is not alive", file=sys.stderr)
            return 2
        if deadline is not None and time.time() >= deadline:
            print(f"timed out waiting for task {args.task_id}", file=sys.stderr)
            return 3
        time.sleep(args.poll_seconds)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run repeated RL tests inside one rjob lease")
    parser.add_argument("--root", required=True, help="shared directory visible to the rjob and the submitter")
    parser.add_argument("--lease-id", required=True)
    subcommands = parser.add_subparsers(dest="command", required=True)

    worker = subcommands.add_parser("worker", help="rjob entrypoint; stay up and run queued tests")
    worker.add_argument("--ttl-seconds", type=float, required=True)
    worker.add_argument("--poll-seconds", type=float, default=0.5)
    worker.add_argument("--reset-ttl", action="store_true")
    worker.set_defaults(func=_command_worker)

    submit = subcommands.add_parser("submit", help="queue one test command")
    submit.add_argument("--cwd", default="")
    submit.add_argument("--timeout-s", type=float)
    submit.add_argument("--env", action="append", default=[])
    submit.add_argument("argv", nargs=argparse.REMAINDER)
    submit.set_defaults(func=_command_submit)

    status = subcommands.add_parser("status")
    status.add_argument("--stale-seconds", type=float, default=20)
    status.set_defaults(func=_command_status)

    renew = subcommands.add_parser("renew", help="extend the lease without restarting the rjob")
    renew.add_argument("--ttl-seconds", type=float, required=True)
    renew.set_defaults(func=_command_renew)

    stop = subcommands.add_parser("stop", help="ask the worker to exit after the current test")
    stop.add_argument("--terminate-task", action="store_true")
    stop.set_defaults(func=_command_stop)

    cancel = subcommands.add_parser(
        "cancel", help="terminate the current test but keep the lease worker alive"
    )
    cancel.set_defaults(func=_command_cancel)

    wait = subcommands.add_parser("wait")
    wait.add_argument("--task-id", required=True)
    wait.add_argument("--timeout-s", type=float)
    wait.add_argument("--poll-seconds", type=float, default=0.2)
    wait.add_argument("--stale-seconds", type=float, default=20)
    wait.set_defaults(func=_command_wait)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "submit" and args.argv and args.argv[0] == "--":
        args.argv = args.argv[1:]
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
