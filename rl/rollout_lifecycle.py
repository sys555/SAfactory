from __future__ import annotations

from dataclasses import dataclass


def colocate_enabled(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def restart_launcher_each_step(
    *, evaluation: bool, colocate: bool, batch_scoped: bool = False
) -> bool:
    """Restart producers whose environments are released after every batch."""
    return not evaluation and (colocate or batch_scoped)


@dataclass
class RolloutProducerWatchdog:
    """Bound producer recovery so a rollout cannot wait forever."""

    started_at: float
    no_progress_timeout_s: float
    hard_timeout_s: float
    max_restarts: int
    progress_count: int = 0
    restart_count: int = 0
    last_progress_at: float | None = None
    activity_marker: str | None = None

    def __post_init__(self) -> None:
        self.no_progress_timeout_s = max(1.0, float(self.no_progress_timeout_s))
        self.hard_timeout_s = max(
            self.no_progress_timeout_s, float(self.hard_timeout_s)
        )
        self.max_restarts = max(0, int(self.max_restarts))
        if self.last_progress_at is None:
            self.last_progress_at = float(self.started_at)

    def observe(self, count: int, *, now: float) -> None:
        count = max(0, int(count))
        if count > self.progress_count:
            self.progress_count = count
            self.last_progress_at = float(now)

    def observe_activity(self, marker: str | None, *, now: float) -> None:
        marker = str(marker or "").strip()
        if marker and marker != self.activity_marker:
            self.activity_marker = marker
            self.last_progress_at = float(now)

    def action(self, *, now: float, producer_running: bool) -> str | None:
        if float(now) - self.started_at >= self.hard_timeout_s:
            return "hard_timeout"
        if not producer_running:
            return "producer_exit"
        if float(now) - float(self.last_progress_at) >= self.no_progress_timeout_s:
            return "no_progress"
        return None

    def record_restart(self, *, now: float) -> bool:
        if self.restart_count >= self.max_restarts:
            return False
        self.restart_count += 1
        self.last_progress_at = float(now)
        return True
