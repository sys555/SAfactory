from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RolloutActivity:
    marker: str | None = None
    last_activity_at: float | None = None
    event: str | None = None
    active_episodes: int | None = None


def read_rollout_activity(
    path: str | Path,
    *,
    max_bytes: int = 1_048_576,
) -> RolloutActivity:
    """Read the newest rollout heartbeat from the tail of timing.jsonl."""
    timing_path = Path(path)
    try:
        with timing_path.open("rb") as handle:
            handle.seek(0, 2)
            end = handle.tell()
            start = max(0, end - max(1, int(max_bytes)))
            handle.seek(start)
            chunk = handle.read()
    except OSError:
        return RolloutActivity()

    lines = chunk.splitlines()
    if start > 0 and lines:
        lines = lines[1:]

    latest_active_episodes: int | None = None
    for raw_line in reversed(lines):
        try:
            record: dict[str, Any] = json.loads(raw_line)
        except (TypeError, ValueError):
            continue

        event = str(record.get("event") or "")
        if event == "active_envs" and latest_active_episodes is None:
            try:
                latest_active_episodes = int(record.get("active_episodes", 0))
            except (TypeError, ValueError):
                latest_active_episodes = 0

        is_activity = event in {"llm_step", "episode"}
        if event == "active_envs":
            try:
                is_activity = int(record.get("active_episodes", 0)) > 0
            except (TypeError, ValueError):
                is_activity = False
        if not is_activity:
            continue

        try:
            timestamp = float(record["ts"])
        except (KeyError, TypeError, ValueError):
            continue
        return RolloutActivity(
            marker=f"{event}:{timestamp:.6f}",
            last_activity_at=timestamp,
            event=event,
            active_episodes=latest_active_episodes,
        )

    return RolloutActivity(active_episodes=latest_active_episodes)
