"""Fixed lease batches for runtime GPFS image archives."""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from dataclasses import replace


class RuntimeImageBatchPool:
    def __init__(self, pool, client, *, size: int, job_id: str):
        self.pool = pool
        self.client = client
        self.size = size
        self.job_id = job_id
        self._condition = asyncio.Condition()
        self._pending = deque()
        self._remaining = 0
        self._batch_id = ""

    def __getattr__(self, name):
        return getattr(self.pool, name)

    async def acquire(self):
        async with self._condition:
            while self._remaining and not self._pending:
                await self._condition.wait()
            if self._pending:
                return self._pending.popleft()
            first = await self.pool.acquire()
            if first is None or not first.runtime_config.get(
                "runtime_image_cache_batch"
            ):
                return first
            if first.runtime != "rjob":
                raise ValueError("runtime image batches require RJob leases")
            if not first.runtime_config.get("runtime_image_cache_dir"):
                raise ValueError(
                    "runtime image batches require runtime_image_cache_dir"
                )
            leases = [first, *await self.pool.take_ready(self.size - 1)]
            if any(
                lease.runtime != "rjob" or lease.runtime_config != first.runtime_config
                for lease in leases
            ):
                raise ValueError("runtime image batches require one RJob configuration")
            self._batch_id = uuid.uuid4().hex
            members = [lease.agent_id for lease in leases]
            self._remaining = len(leases)
            for lease in leases:
                config = dict(lease.runtime_config)
                config["runtime_image_cache_batch_id"] = self._batch_id
                config["runtime_image_cache_batch_members"] = members
                self._pending.append(replace(lease, runtime_config=config))
            return self._pending.popleft()

    async def done(self, lease, result=None, reusable=None):
        try:
            if lease.runtime_config.get("runtime_image_cache_batch_id"):
                await self.client.image_batch_member_done(lease, self.job_id)
            await self.pool.done(lease, result, reusable=reusable)
        finally:
            if lease.runtime_config.get("runtime_image_cache_batch_id"):
                async with self._condition:
                    self._remaining -= 1
                    if self._remaining == 0:
                        try:
                            await self.client.finish_image_batch(self._batch_id)
                        finally:
                            self._condition.notify_all()
