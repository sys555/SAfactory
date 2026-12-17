from __future__ import annotations

import asyncio
from types import MethodType, SimpleNamespace

from manager.simulation_worker import (
    _EpisodeStartWaveGate,
    SimulationWorkerGroup,
    _GroupFillGate,
    _uses_native_runner_reward,
)
from manager.types import SimulationAgentLease, SimulationStartResult


def _lease_with_reward_source(value: object) -> SimulationAgentLease:
    return SimulationAgentLease(
        agent_name="test",
        agent_id="test-1",
        group_id="group-1",
        image="test:latest",
        row_id=1,
        env_params={"reward_source": value},
    )


def test_native_runner_reward_detection() -> None:
    assert _uses_native_runner_reward(_lease_with_reward_source(" runner "))
    assert _uses_native_runner_reward(_lease_with_reward_source("RUNNER"))
    assert not _uses_native_runner_reward(_lease_with_reward_source("rule_evaluator"))
    assert not _uses_native_runner_reward(_lease_with_reward_source(None))


def test_episode_start_wave_gate_releases_in_batches(monkeypatch) -> None:
    async def scenario() -> None:
        now = 100.0

        def monotonic() -> float:
            return now

        async def sleep(delay: float) -> None:
            nonlocal now
            now += delay

        monkeypatch.setattr("manager.simulation_worker.time.monotonic", monotonic)
        monkeypatch.setattr("manager.simulation_worker.asyncio.sleep", sleep)
        gate = _EpisodeStartWaveGate(2, 10.0)

        await gate.wait()
        await gate.wait()
        assert now == 100.0
        await gate.wait()
        assert now == 110.0

    asyncio.run(scenario())


def test_run_all_stops_snapshot_after_workers_finish() -> None:
    async def scenario() -> None:
        group = object.__new__(SimulationWorkerGroup)
        group.lease_pool = SimpleNamespace(pool_size=1, stop_reason="")
        group.worker_count = 1
        group._group_fill = _GroupFillGate(0)
        group._episode_start_gate = _EpisodeStartWaveGate(0, 0.0)
        group.cfg = SimpleNamespace(job_id="snapshot-shutdown-test")
        group._results = {
            "session-1": SimulationStartResult(
                session_id="session-1",
                status="succeeded",
                total_reward=1.0,
                step_count=1,
                terminated=True,
                truncated=False,
            )
        }
        group._results_lock = asyncio.Lock()

        snapshot_started = asyncio.Event()
        snapshot_stopped = asyncio.Event()

        async def snapshot_loop(_self: SimulationWorkerGroup) -> None:
            snapshot_started.set()
            try:
                await asyncio.Future()
            finally:
                snapshot_stopped.set()

        async def worker_loop(_self: SimulationWorkerGroup, worker_id: int) -> None:
            assert worker_id == 0
            await snapshot_started.wait()

        group._active_snapshot_loop = MethodType(snapshot_loop, group)
        group._worker_loop = MethodType(worker_loop, group)

        summary = await asyncio.wait_for(group.run_all(), timeout=1.0)

        assert summary.status == "succeeded"
        assert summary.total_episodes == 1
        assert snapshot_stopped.is_set()

    asyncio.run(scenario())
