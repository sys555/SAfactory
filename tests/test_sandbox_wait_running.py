from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from clusters import sandbox_cluster
from clusters.sandbox_cluster import SandboxClusterBackend


class _Manager:
    def __init__(self, statuses):
        self._statuses = iter(statuses)

    def get_sandbox_info(self, _sandbox_id: str):
        return SimpleNamespace(status=next(self._statuses))


def _run_in_event_loop(func, *args, **kwargs):
    async def direct_to_thread(callable_, *call_args):
        return callable_(*call_args)

    original = sandbox_cluster.asyncio.to_thread
    sandbox_cluster.asyncio.to_thread = direct_to_thread
    try:
        return asyncio.run(func(*args, **kwargs))
    finally:
        sandbox_cluster.asyncio.to_thread = original


def test_wait_running_returns_platform_message() -> None:
    manager = _Manager([
        SimpleNamespace(state="Pending", reason="PodInitializing", message="mounting volume"),
        SimpleNamespace(state="Running", reason="Ready", message="execd installed"),
    ])

    result = _run_in_event_loop(
        SandboxClusterBackend()._wait_running,
        "sandbox-id",
        timeout_s=1,
        poll_interval_s=0.01,
        manager=manager,
    )

    assert result["message"] == "execd installed"


def test_wait_running_timeout_includes_platform_message() -> None:
    status = SimpleNamespace(
        state="Pending", reason="PodInitializing", message="FailedMount: AFS unavailable"
    )

    class Manager:
        def get_sandbox_info(self, _sandbox_id: str):
            return SimpleNamespace(status=status)

    with pytest.raises(TimeoutError, match="FailedMount: AFS unavailable"):
        _run_in_event_loop(
            SandboxClusterBackend()._wait_running,
            "sandbox-id",
            timeout_s=0.2,
            poll_interval_s=0.01,
            manager=Manager(),
        )
