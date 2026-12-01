from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


def normalize_group_ids(values: Iterable[Any] | None) -> list[str]:
    """Return non-empty group IDs in first-seen order without duplicates."""
    if isinstance(values, (str, bytes)):
        values = (values,)
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values or ():
        group_id = str(value or "").strip()
        if not group_id or group_id in seen:
            continue
        seen.add(group_id)
        normalized.append(group_id)
    return normalized


def launcher_skip_group_args(values: Iterable[Any] | None) -> list[str]:
    return [
        argument
        for group_id in normalize_group_ids(values)
        for argument in ("--skip-group-id", group_id)
    ]


def group_ids_from_metadata(metadata: Mapping[Any, Any] | None) -> list[str]:
    values: list[Any] = []
    for group_ids in (metadata or {}).values():
        if isinstance(group_ids, (str, bytes)):
            values.append(group_ids)
        elif isinstance(group_ids, Iterable):
            values.extend(group_ids)
    return normalize_group_ids(values)
