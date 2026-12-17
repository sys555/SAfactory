"""Durable acknowledgement state for one rollout buffer run."""

from __future__ import annotations

import json
import os
import tempfile
import hashlib
from pathlib import Path


class RolloutProgress:
    SCHEMA_VERSION = 2

    def __init__(self, path: Path, *, db_url: str, job_session: str) -> None:
        self.path = path
        self.db_url = db_url
        self.db_identity = database_identity(db_url)
        self.job_session = job_session
        self.acked_groups: set[str] = set()
        self.last_acked_batch: str | None = None
        self.loaded = False

    @classmethod
    def load(cls, path: Path, *, db_url: str, job_session: str) -> RolloutProgress:
        state = cls(path, db_url=db_url, job_session=job_session)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                data.get("db_url") == db_url
                and data.get("db_identity") == state.db_identity
                and data.get("job_session") == job_session
                and data.get("schema_version") == cls.SCHEMA_VERSION
            ):
                state.acked_groups = set(data.get("acked_groups") or ())
                state.last_acked_batch = data.get("last_acked_batch")
                state.loaded = True
        return state

    async def skip_existing_finished(self, manager, *, page_size: int = 500) -> None:
        """Preserve restart_training behavior for a run without a checkpoint."""
        cursor = 0
        while True:
            page = await manager.list_environment_rows(
                after_id=cursor, finished=True, limit=page_size
            )
            if not page:
                break
            for env in page:
                group_id = str(env.get("group_id") or "")
                if group_id:
                    self.acked_groups.add(group_id)
                cursor = max(cursor, int(env["id"]))
            if len(page) < page_size:
                break
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "db_url": self.db_url,
            "db_identity": self.db_identity,
            "job_session": self.job_session,
            "acked_groups": sorted(self.acked_groups),
            "last_acked_batch": self.last_acked_batch,
        }
        fd, temp_path = tempfile.mkstemp(
            prefix=".rollout-progress-", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, self.path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def acknowledge(self, batch_id: str, group_ids: set[str]) -> None:
        previous_groups = self.acked_groups.copy()
        previous_batch = self.last_acked_batch
        self.acked_groups.update(group_ids)
        self.last_acked_batch = batch_id
        try:
            self.save()
        except Exception:
            self.acked_groups = previous_groups
            self.last_acked_batch = previous_batch
            raise

    async def terminal_rows(
        self,
        manager,
        *,
        page_size: int = 500,
        llm_model: str | None = None,
    ) -> list[dict]:
        """Fetch terminal rows for completed environments in unacknowledged groups.

        Environments are inserted before execution and may finish out of primary-key
        order. Scanning the indexed finished subset from the beginning avoids losing
        a low-ID environment that completes after the scan cursor has passed it.
        """
        cursor = 0
        finished_ids: list[str] = []
        while True:
            page = await manager.list_environment_rows(
                after_id=cursor, finished=True, limit=page_size
            )
            if not page:
                break
            for env in page:
                env_id = str(env.get("env_id") or "")
                group_id = str(env.get("group_id") or "")
                if env_id and group_id and group_id not in self.acked_groups:
                    finished_ids.append(env_id)
                cursor = max(cursor, int(env["id"]))
            if len(page) < page_size:
                break

        rows: list[dict] = []
        for offset in range(0, len(finished_ids), page_size):
            terminal_kwargs = {"llm_model": llm_model} if llm_model else {}
            rows.extend(
                await manager.list_terminal_steps_for_sessions(
                    finished_ids[offset : offset + page_size],
                    **terminal_kwargs,
                )
            )
        return rows


def database_identity(db_url: str) -> str | None:
    if not db_url.startswith("sqlite:///"):
        return None
    try:
        stat = os.stat(db_url[len("sqlite:///") :])
    except OSError:
        return None
    return f"{stat.st_dev}:{stat.st_ino}"


def checkpoint_path(run_dir: str, db_url: str) -> Path:
    key = hashlib.sha256(db_url.encode("utf-8")).hexdigest()[:16]
    return Path(run_dir) / f"rollout-progress-{key}.json"
