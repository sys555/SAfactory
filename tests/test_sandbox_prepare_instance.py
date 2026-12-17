from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

from clusters import sandbox_cluster
from clusters.sandbox_cluster import SandboxClusterBackend, SandboxCommandOutput


def test_prepare_instance_bootstraps_runtime_image_cache(monkeypatch) -> None:
    commands: list[str] = []

    async def run_command(sandbox, command: str, *, timeout_s: float):
        commands.append(command)
        return SandboxCommandOutput(exit_code=0, stdout="", stderr="")

    monkeypatch.setattr(sandbox_cluster, "run_sandbox_command", run_command)
    backend = SandboxClusterBackend(cluster_cfg={"job_id": "training-run"})
    cache_dir = "/sandbox-data/results/coding-agent-runtime-image-cache-training-run"

    asyncio.run(
        backend._prepare_instance(
            SimpleNamespace(id="sandbox-id"),
            {
                "result_artifact_root": "/sandbox-data/results/coding-agent/episodes",
                "env": {"SAFACTORY_RUNTIME_IMAGE_CACHE_DIR": cache_dir},
            },
        )
    )

    assert len(commands) == 1
    assert f"mkdir -p -- {cache_dir}" in commands[0]
    assert f"mktemp {cache_dir}/.safactory-write-XXXXXX" in commands[0]


def test_prepare_instance_uploads_embedded_files_outside_command(
    monkeypatch, tmp_path,
) -> None:
    commands: list[str] = []
    uploads: list[tuple[str, bytes, int]] = []

    async def run_command(sandbox, command: str, *, timeout_s: float):
        commands.append(command)
        return SandboxCommandOutput(exit_code=0, stdout="", stderr="")

    class Files:
        async def write_file(self, path: str, data: bytes, *, mode: int):
            uploads.append((path, data, mode))

    runner = tmp_path / "runner.py"
    runner.write_bytes(b"r" * 300_000)
    helper = tmp_path / "helper.py"
    helper.write_bytes(b"helper")
    os.chmod(helper, 0o755)
    monkeypatch.setattr(sandbox_cluster, "run_sandbox_command", run_command)
    backend = SandboxClusterBackend(cluster_cfg={"job_id": "training-run"})

    run_command, runner_path = asyncio.run(
        backend._prepare_instance(
            SimpleNamespace(id="sandbox-id", files=Files()),
            {
                "result_artifact_root": "/sandbox-data/results/coding-agent/episodes",
                "runner_entrypoint": {"target": "/work/safactory/runner.py"},
                "run_command": "python /work/safactory/runner.py",
                "embedded_files": [
                    {"source": str(runner), "target": "/work/safactory/runner.py"},
                    {"source": str(helper), "target": "/work/safactory/helper.py"},
                ],
            },
        )
    )

    assert len(commands) == 1
    assert len(commands[0]) < 10_000
    assert "mkdir -p -- /work/safactory /work/safactory/instances/sandbox-id" in commands[0]
    assert "base64" not in commands[0]
    assert runner_path == "/work/safactory/instances/sandbox-id/runner.py"
    assert run_command == f"python {runner_path}"
    assert uploads == [
        (runner_path, b"r" * 300_000, 644),
        ("/work/safactory/helper.py", b"helper", 755),
    ]


def test_prepare_instance_retries_transient_embedded_file_upload(
    monkeypatch, tmp_path,
) -> None:
    attempts = 0

    async def run_command(sandbox, command: str, *, timeout_s: float):
        return SandboxCommandOutput(exit_code=0, stdout="", stderr="")

    class Files:
        async def write_file(self, path: str, data: bytes, *, mode: int):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise TimeoutError("transient execd proxy timeout")

    runner = tmp_path / "runner.py"
    runner.write_bytes(b"runner")
    monkeypatch.setattr(sandbox_cluster, "run_sandbox_command", run_command)
    backend = SandboxClusterBackend(cluster_cfg={"job_id": "training-run"})

    asyncio.run(
        backend._prepare_instance(
            SimpleNamespace(id="sandbox-id", files=Files()),
            {
                "result_artifact_root": "/sandbox-data/results/coding-agent/episodes",
                "runner_entrypoint": {"target": "/work/safactory/runner.py"},
                "run_command": "python /work/safactory/runner.py",
                "embedded_files": [
                    {"source": str(runner), "target": "/work/safactory/runner.py"},
                ],
                "embedded_file_max_attempts": 3,
                "embedded_file_retry_backoff_s": 0,
            },
        )
    )

    assert attempts == 3
