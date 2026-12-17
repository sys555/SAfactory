from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from clusters.sandbox_cluster import SandboxCommandOutput
from manager.sandbox_episode_runner import SandboxEpisodeRunner
from manager.types import SimulationAgentLease, SimulationStartRequest


class _Files:
    def __init__(self) -> None:
        self.writes: list[tuple[str, str, int]] = []
        self.deletes: list[list[str]] = []

    async def write_file(self, path: str, data: str, *, mode: int) -> None:
        self.writes.append((path, data, mode))

    async def delete_files(self, paths: list[str]) -> None:
        self.deletes.append(paths)


class SandboxPayloadTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_large_request_uses_file_instead_of_argv_or_environment(self) -> None:
        files = _Files()
        sandbox = SimpleNamespace(files=files)
        lease = SimulationAgentLease(
            agent_name="coding_agent",
            agent_id="agent-1",
            group_id="group-1",
            image="test",
            row_id=1,
            runtime="sandbox",
            runtime_handle=sandbox,
            resource_id="sandbox-1",
            run_command="python /work/runner.py",
            result_mode="exit_code",
        )
        marker = "payload-marker-" + "x" * 300_000
        request = SimulationStartRequest(
            job_id="job-1",
            session_id="session-1",
            agent_name="coding_agent",
            agent_id="agent-1",
            group_id="group-1",
            gateway_base_url="http://gateway/v1/sessions",
            model="test-model",
            temperature=1.0,
            max_steps=1,
            storage_type="sqlite",
            env_params={"dataset": {"prompt": marker}},
        )
        commands: list[str] = []

        async def run_command(_sandbox, command: str, *, timeout_s: float):
            del _sandbox, timeout_s
            commands.append(command)
            return SandboxCommandOutput(0, "", "")

        with patch("manager.sandbox_episode_runner.run_sandbox_command", run_command):
            result = await SandboxEpisodeRunner(timeout_s=60).start(lease, request)

        self.assertEqual(result.status, "succeeded")
        self.assertEqual(len(files.writes), 1)
        payload_path, payload, mode = files.writes[0]
        self.assertEqual(mode, 600)
        self.assertEqual(json.loads(payload)["env_params"]["dataset"]["prompt"], marker)
        self.assertNotIn(marker, commands[0])
        self.assertNotIn("SAFACTORY_START_REQUEST_JSON", commands[0])
        self.assertIn(f"< {payload_path}", commands[0])
        self.assertEqual(files.deletes, [[payload_path]])

    async def test_runner_reward_retry_removes_only_current_session_harbor_results(self) -> None:
        files = _Files()
        sandbox = SimpleNamespace(files=files)
        lease = SimulationAgentLease(
            agent_name="coding_agent",
            agent_id="agent-1",
            group_id="group-1",
            image="test",
            row_id=1,
            runtime="sandbox",
            runtime_handle=sandbox,
            resource_id="sandbox-1",
            run_command="python /work/runner.py",
            result_mode="json",
            env_params={"reward_source": "runner"},
        )
        request = SimulationStartRequest(
            job_id="job-1",
            session_id="session-1",
            agent_name="coding_agent",
            agent_id="agent-1",
            group_id="group-1",
            gateway_base_url="http://gateway/v1/sessions",
            model="test-model",
            temperature=1.0,
            max_steps=1,
            storage_type="sqlite",
            env_params={"reward_source": "runner"},
        )
        commands: list[str] = []

        async def run_command(_sandbox, command: str, *, timeout_s: float):
            del _sandbox, timeout_s
            commands.append(command)
            if command.startswith("cat -- "):
                return SandboxCommandOutput(
                    0,
                    json.dumps(
                        {
                            "session_id": "session-1",
                            "status": "succeeded",
                            "total_reward": 10,
                            "step_count": 1,
                            "terminated": True,
                            "truncated": False,
                        }
                    ),
                    "",
                )
            return SandboxCommandOutput(0, "", "")

        with patch("manager.sandbox_episode_runner.run_sandbox_command", run_command):
            result = await SandboxEpisodeRunner(timeout_s=60).start(lease, request)

        self.assertEqual(result.status, "succeeded")
        self.assertIn(
            "rm -rf -- /sandbox-data/results/job-1/session-1/harbor",
            commands[0],
        )
        self.assertNotIn("/sandbox-data/results/job-1/harbor", commands[0])


    async def test_direct_retry_uses_fresh_attempt_artifacts(self) -> None:
        lease = SimulationAgentLease(
            agent_name="coding_agent", agent_id="agent-1", group_id="group-1",
            image="test", row_id=1, runtime="sandbox",
            runtime_handle=SimpleNamespace(files=_Files()), resource_id="sandbox-1",
            run_command="python /work/runner.py", result_mode="json",
            env_params={"reward_source": "runner", "execution_backend": "swe_direct"},
        )
        request = SimulationStartRequest(
            job_id="job-1", session_id="session-1", agent_name="coding_agent",
            agent_id="agent-1", group_id="group-1", gateway_base_url="http://gateway/v1/sessions",
            model="test-model", temperature=1.0, max_steps=1, storage_type="sqlite",
            env_params=lease.env_params,
        )
        commands = []

        async def run_command(_sandbox, command, *, timeout_s):
            commands.append(command)
            body = {"session_id": request.session_id, "status": "succeeded", "total_reward": 1}
            return SandboxCommandOutput(0, json.dumps(body) if command.startswith("cat -- ") else "", "")

        with patch("manager.sandbox_episode_runner.run_sandbox_command", run_command):
            first = await SandboxEpisodeRunner(timeout_s=60).start(lease, request)
            second = await SandboxEpisodeRunner(timeout_s=60).start(lease, request)
        paths = [item.metrics["result_artifact_path"] for item in (first, second)]
        self.assertNotEqual(*paths)
        for path in paths:
            self.assertIn("/session-1/attempts/", path)
            self.assertIn("cat -- " + path, commands)
            self.assertTrue(any("SAFACTORY_RESULT_PATH=" + path in cmd for cmd in commands))
        self.assertFalse(any("rm -rf" in cmd for cmd in commands))


if __name__ == "__main__":
    unittest.main()
