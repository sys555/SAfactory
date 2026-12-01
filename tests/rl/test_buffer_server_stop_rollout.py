from __future__ import annotations

import asyncio
import subprocess
import unittest
from unittest.mock import patch

from rl.process_control import stop_process_gracefully


async def _run_inline(function, /, *args, **kwargs):
    return function(*args, **kwargs)


class _FakeProcess:
    def __init__(self, *, wait_results: list[object]) -> None:
        self.pid = 12345
        self._wait_results = iter(wait_results)
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_timeouts: list[float] = []
        self._running = True

    def poll(self):
        return None if self._running else 0

    def terminate(self) -> None:
        self.terminate_calls += 1

    def kill(self) -> None:
        self.kill_calls += 1
        self._running = False

    def wait(self, *, timeout: float):
        self.wait_timeouts.append(timeout)
        result = next(self._wait_results)
        if isinstance(result, BaseException):
            raise result
        self._running = False
        return result


class StopRolloutTest(unittest.TestCase):
    def test_graceful_stop_uses_sigterm_and_does_not_kill(self) -> None:
        process = _FakeProcess(wait_results=[130])

        with patch("rl.process_control.asyncio.to_thread", side_effect=_run_inline):
            graceful = asyncio.run(stop_process_gracefully(process, timeout_s=7.0))

        self.assertEqual(process.terminate_calls, 1)
        self.assertEqual(process.kill_calls, 0)
        self.assertEqual(process.wait_timeouts, [7.0])
        self.assertIs(graceful, True)

    def test_graceful_timeout_falls_back_to_kill(self) -> None:
        timeout = subprocess.TimeoutExpired(cmd="launcher.py", timeout=7.0)
        process = _FakeProcess(wait_results=[timeout, -9])

        with patch("rl.process_control.asyncio.to_thread", side_effect=_run_inline):
            graceful = asyncio.run(stop_process_gracefully(process, timeout_s=7.0))

        self.assertEqual(process.terminate_calls, 1)
        self.assertEqual(process.kill_calls, 1)
        self.assertEqual(process.wait_timeouts, [7.0, 10.0])
        self.assertIs(graceful, False)


if __name__ == "__main__":
    unittest.main()
