from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from rl.rollout_progress import RolloutProgress, checkpoint_path


class FakeManager:
    def __init__(self) -> None:
        self.envs = [
            {
                "id": 1,
                "env_id": "slow",
                "group_id": "group-slow",
                "finished": False,
            },
            {
                "id": 2,
                "env_id": "fast",
                "group_id": "group-fast",
                "finished": True,
            },
        ]
        self.finished_filters: list[bool | None] = []

    async def list_environment_rows(
        self,
        *,
        after_id: int = 0,
        limit: int | None = None,
        finished: bool | None = None,
    ) -> list[dict]:
        self.finished_filters.append(finished)
        rows = [row for row in self.envs if row["id"] > after_id]
        if finished is not None:
            rows = [row for row in rows if row["finished"] == finished]
        return rows[:limit] if limit is not None else rows

    async def list_terminal_steps_for_sessions(self, env_ids: list[str]) -> list[dict]:
        return [{"env_id": env_id} for env_id in env_ids]


def _state(tmp_path: Path, manager: FakeManager) -> RolloutProgress:
    db = tmp_path / "training.db"
    db.touch(exist_ok=True)
    state = RolloutProgress.load(
        checkpoint_path(str(tmp_path), f"sqlite:///{db}"),
        db_url=f"sqlite:///{db}",
        job_session="job",
    )
    state.save()
    return state


def test_late_finishing_env_survives_checkpoint_restart(tmp_path: Path) -> None:
    manager = FakeManager()
    state = _state(tmp_path, manager)

    assert asyncio.run(state.terminal_rows(manager, page_size=2)) == [
        {"env_id": "fast"}
    ]
    state.acknowledge("batch-1", {"group-fast"})

    manager.envs[0]["finished"] = True
    restored = RolloutProgress.load(
        state.path, db_url=state.db_url, job_session="job"
    )
    assert restored.last_acked_batch == "batch-1"
    assert asyncio.run(restored.terminal_rows(manager, page_size=2)) == [
        {"env_id": "slow"}
    ]
    assert all(value is True for value in manager.finished_filters)


def test_recreated_database_discards_acknowledged_groups(tmp_path: Path) -> None:
    db = tmp_path / "training.db"
    db.touch()
    url = f"sqlite:///{db}"
    path = checkpoint_path(str(tmp_path), url)
    state = RolloutProgress.load(path, db_url=url, job_session="job")
    state.acked_groups.add("old")
    state.save()

    db.unlink()
    db.touch()
    restored = RolloutProgress.load(path, db_url=url, job_session="job")
    assert restored.acked_groups == set()
    assert not restored.loaded


def test_restart_skips_only_preexisting_finished_groups(tmp_path: Path) -> None:
    manager = FakeManager()
    state = _state(tmp_path, manager)

    asyncio.run(state.skip_existing_finished(manager, page_size=2))
    assert state.acked_groups == {"group-fast"}

    manager.envs[0]["finished"] = True
    assert asyncio.run(state.terminal_rows(manager, page_size=2)) == [
        {"env_id": "slow"}
    ]


def test_terminal_read_failure_remains_retryable(tmp_path: Path) -> None:
    manager = FakeManager()
    state = _state(tmp_path, manager)

    async def fail_once(env_ids: list[str]) -> list[dict]:
        raise RuntimeError("temporary read failure")

    manager.list_terminal_steps_for_sessions = fail_once
    with pytest.raises(RuntimeError, match="temporary read failure"):
        asyncio.run(state.terminal_rows(manager, page_size=2))

    restored = RolloutProgress.load(
        state.path, db_url=state.db_url, job_session="job"
    )
    assert restored.acked_groups == set()
    manager.list_terminal_steps_for_sessions = lambda env_ids: asyncio.sleep(
        0, result=[{"env_id": env_id} for env_id in env_ids]
    )
    assert asyncio.run(restored.terminal_rows(manager, page_size=2)) == [
        {"env_id": "fast"}
    ]


def test_acknowledging_group_drops_all_oversample_candidates(tmp_path: Path) -> None:
    manager = FakeManager()
    manager.envs = [
        {
            "id": index,
            "env_id": f"env-{index}",
            "group_id": "group-one",
            "finished": True,
        }
        for index in range(1, 13)
    ]
    state = _state(tmp_path, manager)

    assert len(asyncio.run(state.terminal_rows(manager, page_size=5))) == 12
    state.acknowledge("batch-1", {"group-one"})
    assert asyncio.run(state.terminal_rows(manager, page_size=5)) == []
    assert state.path.stat().st_size < 1024


def test_unfinished_environments_never_enter_checkpoint(tmp_path: Path) -> None:
    manager = FakeManager()
    manager.envs = [
        {
            "id": index,
            "env_id": f"pending-{index}",
            "group_id": f"group-{index}",
            "finished": False,
        }
        for index in range(1, 10_001)
    ]
    state = _state(tmp_path, manager)

    assert asyncio.run(state.terminal_rows(manager, page_size=500)) == []
    assert state.path.stat().st_size < 1024
    assert manager.finished_filters == [True]
