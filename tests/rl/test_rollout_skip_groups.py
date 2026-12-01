from __future__ import annotations

import uuid

from args import parse_simulation_args
from core.data_manager.yaml_aggregator import _expand_environment_rows
from rl.rollout_ids import (
    group_ids_from_metadata,
    launcher_skip_group_args,
    normalize_group_ids,
)


def test_metadata_group_ids_are_flattened_and_deduplicated() -> None:
    metadata = {"1": ["group-a", "group-b"], "2": ["group-b", "group-c"]}

    assert group_ids_from_metadata(metadata) == ["group-a", "group-b", "group-c"]
    assert normalize_group_ids([" group-a ", "", None, "group-a"]) == ["group-a"]
    assert normalize_group_ids("group-a") == ["group-a"]


def test_launcher_args_forward_each_completed_group() -> None:
    assert launcher_skip_group_args(["group-a", "group-a", "group-b"]) == [
        "--skip-group-id",
        "group-a",
        "--skip-group-id",
        "group-b",
    ]


def test_skip_group_id_cli_can_be_repeated() -> None:
    args = parse_simulation_args(
        ["--skip-group-id", "group-a", "--skip-group-id", "group-b"]
    )

    assert args.skip_group_ids == ["group-a", "group-b"]


def test_environment_rows_exclude_completed_groups_before_expansion() -> None:
    configs = [
        {"env_name": "tmax", "task_idx": 1, "env_num": 3},
        {"env_name": "tmax", "task_idx": 2, "env_num": 3},
    ]
    completed = str(uuid.uuid5(uuid.NAMESPACE_OID, "tmax:1"))
    expected = str(uuid.uuid5(uuid.NAMESPACE_OID, "tmax:2"))

    rows = _expand_environment_rows(
        "rollout-job",
        configs,
        skip_group_ids=[completed, completed],
    )

    assert len(rows) == 3
    assert {row["group_id"] for row in rows} == {expected}
