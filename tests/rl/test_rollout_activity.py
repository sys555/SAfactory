from __future__ import annotations

import json

from rl.rollout_activity import read_rollout_activity


def _write_events(path, events: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(event) + "\n" for event in events),
        encoding="utf-8",
    )


def test_active_episode_snapshot_is_a_heartbeat(tmp_path) -> None:
    path = tmp_path / "timing.jsonl"
    _write_events(
        path,
        [
            {"event": "llm_step", "ts": 10.0},
            {"event": "active_envs", "ts": 20.0, "active_episodes": 7},
        ],
    )

    activity = read_rollout_activity(path)

    assert activity.marker == "active_envs:20.000000"
    assert activity.last_activity_at == 20.0
    assert activity.active_episodes == 7


def test_idle_snapshot_does_not_hide_previous_real_activity(tmp_path) -> None:
    path = tmp_path / "timing.jsonl"
    _write_events(
        path,
        [
            {"event": "episode", "ts": 10.0},
            {"event": "active_envs", "ts": 20.0, "active_episodes": 0},
        ],
    )

    activity = read_rollout_activity(path)

    assert activity.marker == "episode:10.000000"
    assert activity.active_episodes == 0


def test_missing_or_malformed_timing_log_has_no_heartbeat(tmp_path) -> None:
    missing = read_rollout_activity(tmp_path / "missing.jsonl")
    assert missing.marker is None

    path = tmp_path / "timing.jsonl"
    path.write_text("not-json\n", encoding="utf-8")
    malformed = read_rollout_activity(path)
    assert malformed.marker is None
