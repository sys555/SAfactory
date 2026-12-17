from __future__ import annotations

import asyncio

from manager.actor_pool import RuntimeAgentPool


class _Allocator:
    runtime = "sandbox"

    def __init__(self):
        self.attempts = 0

    async def allocate(self, **_kwargs):
        self.attempts += 1
        raise TimeoutError("transient Sandbox startup failure")


def test_allocation_failure_is_not_requeued() -> None:
    allocator = _Allocator()
    pool = RuntimeAgentPool(
        repo=object(),
        allocator=allocator,
        pool_size=1,
        startup_concurrency=8,
    )
    pool._image_by_env = {"patch": "example.invalid/runtime:latest"}
    row = {
        "id": 1,
        "env_name": "patch",
        "env_id": "task-1",
        "group_id": "group-1",
        "env_params": {},
    }

    assert asyncio.run(pool._fill_slot(row)) is None
    assert allocator.attempts == 1
    assert not pool._retry_rows
    assert not pool.has_pending_work
