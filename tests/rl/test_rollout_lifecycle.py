from __future__ import annotations

from rl.rollout_lifecycle import (
    RolloutProducerWatchdog,
    colocate_enabled,
    restart_launcher_each_step,
)


def test_non_colocate_launcher_stays_resident_between_steps() -> None:
    assert restart_launcher_each_step(evaluation=False, colocate=False) is False


def test_batch_scoped_non_colocate_launcher_restarts_between_steps() -> None:
    assert restart_launcher_each_step(
        evaluation=False, colocate=False, batch_scoped=True
    ) is True
    assert restart_launcher_each_step(
        evaluation=True, colocate=False, batch_scoped=True
    ) is False


def test_colocate_launcher_restarts_between_training_steps() -> None:
    assert restart_launcher_each_step(evaluation=False, colocate=True) is True
    assert restart_launcher_each_step(evaluation=True, colocate=True) is False


def test_colocate_env_value_parsing() -> None:
    assert colocate_enabled("true") is True
    assert colocate_enabled("1") is True
    assert colocate_enabled("false") is False
    assert colocate_enabled(None) is False


def test_rollout_watchdog_tracks_progress_and_bounds_restarts() -> None:
    watchdog = RolloutProducerWatchdog(
        started_at=100.0,
        no_progress_timeout_s=30.0,
        hard_timeout_s=90.0,
        max_restarts=2,
    )

    assert watchdog.action(now=110.0, producer_running=True) is None
    watchdog.observe(1, now=120.0)
    assert watchdog.action(now=145.0, producer_running=True) is None
    assert watchdog.action(now=150.0, producer_running=True) == "no_progress"
    assert watchdog.record_restart(now=150.0) is True
    assert watchdog.action(now=151.0, producer_running=False) == "producer_exit"
    assert watchdog.record_restart(now=151.0) is True
    assert watchdog.record_restart(now=152.0) is False
    assert watchdog.action(now=190.0, producer_running=True) == "hard_timeout"


def test_rollout_watchdog_detects_dead_producer_without_waiting() -> None:
    watchdog = RolloutProducerWatchdog(
        started_at=0.0,
        no_progress_timeout_s=30.0,
        hard_timeout_s=90.0,
        max_restarts=1,
    )

    assert watchdog.action(now=1.0, producer_running=False) == "producer_exit"


def test_rollout_watchdog_activity_heartbeat_extends_progress_deadline() -> None:
    watchdog = RolloutProducerWatchdog(
        started_at=100.0,
        no_progress_timeout_s=30.0,
        hard_timeout_s=120.0,
        max_restarts=1,
    )

    watchdog.observe_activity("llm_step:1", now=125.0)
    assert watchdog.action(now=150.0, producer_running=True) is None
    watchdog.observe_activity("llm_step:1", now=151.0)
    assert watchdog.action(now=155.0, producer_running=True) == "no_progress"
    watchdog.observe_activity("active_envs:2", now=156.0)
    assert watchdog.action(now=180.0, producer_running=True) is None
