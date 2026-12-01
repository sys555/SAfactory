import asyncio
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

from manager.runtime_image_batch import RuntimeImageBatchPool
from manager.types import SimulationAgentLease


def test_fixed_batch_drains_before_next_batch_and_includes_short_tail():
    async def scenario():
        class Pool:
            def __init__(self):
                self.ready = deque(
                    SimulationAgentLease(
                        "tmax",
                        str(i),
                        "g",
                        "image",
                        i,
                        runtime="rjob",
                        runtime_config={
                            "runtime_image_cache_batch": True,
                            "runtime_image_cache_dir": "/tmp/cache",
                        },
                    )
                    for i in range(5)
                )

            async def acquire(self):
                return self.ready.popleft() if self.ready else None

            async def take_ready(self, limit):
                return [
                    self.ready.popleft() for _ in range(min(limit, len(self.ready)))
                ]

            async def done(self, *args, **kwargs):
                pass

        client = SimpleNamespace(
            finish_image_batch=AsyncMock(), image_batch_member_done=AsyncMock()
        )
        batches = RuntimeImageBatchPool(Pool(), client, size=3, job_id="job")
        leases = [await batches.acquire() for _ in range(3)]
        assert all(
            lease.runtime_config["runtime_image_cache_batch_members"] == ["0", "1", "2"]
            for lease in leases
        )
        next_lease = asyncio.create_task(batches.acquire())
        await asyncio.sleep(0)
        assert not next_lease.done()
        for lease in leases[:2]:
            await batches.done(lease)
        assert not next_lease.done()
        client.finish_image_batch.assert_not_awaited()
        await batches.done(leases[2])
        tail = [await next_lease, await batches.acquire()]
        assert (
            tail[0].runtime_config["runtime_image_cache_batch_id"]
            != leases[0].runtime_config["runtime_image_cache_batch_id"]
        )
        assert tail[0].runtime_config["runtime_image_cache_batch_members"] == ["3", "4"]
        for lease in tail:
            await batches.done(lease)
        assert await batches.acquire() is None
        assert client.finish_image_batch.await_count == 2
        assert client.image_batch_member_done.await_count == 5

    asyncio.run(scenario())
