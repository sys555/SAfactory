import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from clusters.rjob_cluster import RJobClusterBackend
from manager.simulation_config import load_agent_start_config


class RJobStartingTimeoutTests(unittest.IsolatedAsyncioTestCase):
    def test_tmax_config_loads_starting_timeout(self):
        repo_root = Path(__file__).resolve().parents[2]
        config = load_agent_start_config(
            str(repo_root / "env/tmax/tmax_rl_start.rjob.yaml")
        )
        backend = RJobClusterBackend(cluster_cfg={"env_types": config})
        rjob_cfg = backend._rjob_cfg_for_env("tmax")
        self.assertEqual(rjob_cfg["starting_timeout_s"], 900.0)

    async def _wait_with_statuses(
        self, statuses, *, starting_timeout_s, running_timeout_s=None
    ):
        clock = [0.0]

        async def advance(seconds):
            clock[0] += seconds

        backend = RJobClusterBackend()
        backend._get_status = AsyncMock(side_effect=statuses)
        with (
            patch("clusters.rjob_cluster.time.monotonic", side_effect=lambda: clock[0]),
            patch("clusters.rjob_cluster.asyncio.sleep", side_effect=advance),
        ):
            return await backend.wait_terminal(
                None,
                "test-job",
                timeout_s=100,
                poll_interval_s=5,
                starting_timeout_s=starting_timeout_s,
                running_timeout_s=running_timeout_s,
            )

    async def test_stuck_in_starting_times_out_early(self):
        with self.assertRaisesRegex(
            TimeoutError, "stuck in Starting after 10.0s"
        ) as caught:
            await self._wait_with_statuses(
                ["Starting", "Starting", "Starting"], starting_timeout_s=10
            )
        self.assertEqual(caught.exception.last_status, "Starting")

    async def test_running_job_keeps_total_timeout(self):
        status, polls = await self._wait_with_statuses(
            ["Starting", "Starting", "Running", "Running", "Succeeded"],
            starting_timeout_s=10,
        )
        self.assertEqual((status, polls), ("Succeeded", 5))

    async def test_total_timeout_still_applies_after_running(self):
        with self.assertRaisesRegex(TimeoutError, "timed out after 100.0s") as caught:
            await self._wait_with_statuses(
                ["Starting"] + ["Running"] * 20, starting_timeout_s=10
            )
        self.assertEqual(caught.exception.last_status, "Running")

    async def test_running_timeout_stops_long_tail_job(self):
        with self.assertRaisesRegex(
            TimeoutError, "exceeded Running limit after 10.0s"
        ) as caught:
            await self._wait_with_statuses(
                ["Running", "Running", "Running"],
                starting_timeout_s=10,
                running_timeout_s=10,
            )
        self.assertEqual(caught.exception.last_status, "Running")

    async def test_starting_timeout_is_opt_in(self):
        status, polls = await self._wait_with_statuses(
            ["Starting", "Starting", "Starting", "Starting", "Succeeded"],
            starting_timeout_s=None,
        )
        self.assertEqual((status, polls), ("Succeeded", 5))
