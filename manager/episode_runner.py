from __future__ import annotations

import asyncio
from typing import Dict, Protocol

from .types import SimulationAgentLease, SimulationStartRequest, SimulationStartResult


class EpisodeRunner(Protocol):
    async def start(
        self,
        lease: SimulationAgentLease,
        request: SimulationStartRequest,
    ) -> SimulationStartResult:
        ...

    async def close(self) -> None:
        ...


class EpisodeRunnerDispatcher:
    def __init__(self, runners: Dict[str, EpisodeRunner]) -> None:
        self._runners = {str(name).strip().lower(): runner for name, runner in runners.items()}

    async def start(
        self,
        lease: SimulationAgentLease,
        request: SimulationStartRequest,
    ) -> SimulationStartResult:
        runtime = str(getattr(lease, "runtime", "docker") or "docker").strip().lower()
        runner = self._runners.get(runtime)
        if runner is None:
            raise RuntimeError(f"Unsupported episode runtime: {runtime!r}")
        return await runner.start(lease, request)

    async def close(self) -> None:
        await asyncio.gather(
            *[runner.close() for runner in self._runners.values()],
            return_exceptions=True,
        )

    async def finish_image_batch(self, batch_id: str) -> None:
        runner = self._runners.get("rjob")
        if runner is not None:
            await runner.finish_image_batch(batch_id)

    async def image_batch_member_done(self, lease: SimulationAgentLease, job_id: str) -> None:
        runner = self._runners.get("rjob")
        if runner is not None:
            runner.image_batch_member_done(lease, job_id)
