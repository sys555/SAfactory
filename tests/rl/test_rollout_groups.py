from __future__ import annotations

from rl.rollout_groups import accumulate_group_batch


def _items(instance_id: str, count: int) -> list[dict]:
    return [{"instance_id": instance_id, "sample": index} for index in range(count)]


def test_oversampled_instance_counts_as_only_one_ready_group() -> None:
    pending: dict[str, list[dict]] = {}

    groups, finished = accumulate_group_batch(
        pending,
        _items("task-a", 24),
        group_size=12,
        required_groups=2,
    )

    assert groups == []
    assert finished == []
    assert len(pending["task-a"]) == 24


def test_full_batch_pops_one_group_per_instance_and_keeps_surplus() -> None:
    pending = {"task-a": _items("task-a", 24)}

    groups, finished = accumulate_group_batch(
        pending,
        _items("task-b", 12),
        group_size=12,
        required_groups=2,
    )

    assert [len(group) for _, group in groups] == [12, 12]
    assert finished == ["task-a", "task-b"]
    assert len(pending["task-a"]) == 12
    assert "task-b" not in pending


def test_streaming_returns_one_complete_group_without_waiting_for_batch() -> None:
    pending: dict[str, list[dict]] = {}

    groups, finished = accumulate_group_batch(
        pending,
        _items("task-a", 8) + _items("task-b", 7),
        group_size=8,
        required_groups=8,
        stream_ready_groups=True,
    )

    assert [instance_id for instance_id, _ in groups] == ["task-a"]
    assert finished == ["task-a"]
    assert len(pending["task-b"]) == 7


def test_streaming_returns_all_complete_groups_from_scan() -> None:
    pending: dict[str, list[dict]] = {}

    groups, finished = accumulate_group_batch(
        pending,
        _items("task-a", 8) + _items("task-b", 8) + _items("task-c", 3),
        group_size=8,
        required_groups=8,
        stream_ready_groups=True,
    )

    assert [instance_id for instance_id, _ in groups] == ["task-a", "task-b"]
    assert finished == ["task-a", "task-b"]
    assert len(pending["task-c"]) == 3
