"""Deterministic dataset preparation for synchronous SWE-Smith validation."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

import yaml


def _stable_task_id(row: dict[str, Any]) -> str:
    extra = row.get("extra_info")
    if isinstance(extra, dict):
        for key in ("instance_id", "task_id", "id"):
            if extra.get(key) is not None:
                return str(extra[key])
    for key in ("instance_id", "task_id", "id", "prompt"):
        if row.get(key) is not None:
            return str(row[key])
    return json.dumps(row, sort_keys=True, default=str)


def _task_id(row: dict[str, Any]) -> str:
    """Return the comparable task identifier used for train/validation splits."""
    extra = row.get("extra_info")
    if isinstance(extra, dict):
        for key in ("instance_id", "task_id", "id"):
            if extra.get(key) is not None:
                return str(extra[key])
    for key in ("instance_id", "task_id", "id"):
        if row.get(key) is not None:
            return str(row[key])
    return _stable_task_id(row)


def prepare_fixed_validation_config(
    config_path: str,
    output_root: str,
    count: int,
    *,
    dataset_override: str | None = None,
    exclude_dataset: str | None = None,
) -> tuple[str, str]:
    """Write a deterministic held-out validation subset plus its manifest.

    ``exclude_dataset`` is normally the train parquet.  Filtering here (rather
    than relying only on a precomputed split) makes the held-out guarantee
    explicit and protects future runs if the source validation parquet changes.
    """
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    envs = config.get("environments") if isinstance(config, dict) else None
    if not isinstance(envs, list) or not envs or not isinstance(envs[0], dict):
        raise ValueError(f"validation config has no environments: {config_path}")
    env = envs[0]
    source = str(dataset_override or env.get("dataset") or "").strip()
    if not source:
        raise ValueError("validation config must specify a parquet dataset")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("fixed SWE-Smith validation requires pyarrow") from exc

    table = pq.read_table(source)
    rows = table.to_pylist()
    excluded_ids: set[str] = set()
    if exclude_dataset:
        excluded_table = pq.read_table(exclude_dataset)
        excluded_ids = {_task_id(row) for row in excluded_table.to_pylist()}
        rows = [row for row in rows if _task_id(row) not in excluded_ids]
    if len(rows) < count:
        exclusion = f" after excluding {len(excluded_ids)} train tasks" if exclude_dataset else ""
        raise ValueError(f"validation dataset has {len(rows)} held-out rows{exclusion}, need {count}")
    ordered = sorted(
        enumerate(rows),
        key=lambda item: (
            hashlib.sha256(_stable_task_id(item[1]).encode()).hexdigest(),
            item[0],
        ),
    )
    selected_indices = [idx for idx, _ in ordered[:count]]
    selected_rows = [rows[index] for index in selected_indices]
    selected = pa.Table.from_pylist(selected_rows, schema=table.schema)
    task_ids = [_stable_task_id(row) for row in selected_rows]
    digest = hashlib.sha256("\n".join(task_ids).encode()).hexdigest()

    root = Path(output_root) / "fixed-subset"
    root.mkdir(parents=True, exist_ok=True)
    stem = f"validation-{count}-{digest[:16]}"
    subset_path = root / f"{stem}.parquet"
    generated_config = root / f"{stem}.yaml"
    manifest_path = root / f"{stem}.manifest.json"
    if not subset_path.exists():
        pq.write_table(selected, subset_path)
    if not generated_config.exists():
        generated = copy.deepcopy(config)
        generated["environments"][0]["dataset"] = str(subset_path)
        generated["environments"][0]["env_num"] = 1
        generated_config.write_text(
            yaml.safe_dump(generated, sort_keys=False), encoding="utf-8"
        )
    if not manifest_path.exists():
        env_name = str(env.get("env_name") or "")
        manifest_path.write_text(
            json.dumps(
                {
                    "source": source,
                    "excluded_dataset": str(exclude_dataset) if exclude_dataset else None,
                    "excluded_task_count": len(excluded_ids),
                    "count": count,
                    "digest": digest,
                    "tasks": [
                        {
                            "subset_index": subset_index,
                            "source_row_index": source_index,
                            "task_id": task_ids[subset_index],
                            "group_id": str(
                                uuid.uuid5(
                                    uuid.NAMESPACE_OID,
                                    f"{env_name}:{subset_index + 1}",
                                )
                            ),
                        }
                        for subset_index, source_index in enumerate(selected_indices)
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return str(generated_config), str(manifest_path)


def prepare_fixed_patcheval_config(
    config_path: str,
    output_root: str,
    count: int,
) -> tuple[str, str]:
    """Materialize a deterministic subset of PatchEval's CVE environments.

    PatchEval uses one JSONL dataset per environment, unlike SWE-Smith's
    single parquet file.  Selecting environments here gives synchronous Slime
    evaluation a fixed denominator while keeping the training config intact.
    """
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"PatchEval config must be a mapping: {config_path}")
    environments = config.get("environments")
    if not isinstance(environments, list) or not environments:
        raise ValueError(f"PatchEval config has no environments: {config_path}")
    if not isinstance(count, int) or count <= 0:
        raise ValueError("PatchEval validation count must be positive")

    normalized: list[tuple[int, dict[str, Any]]] = []
    for index, environment in enumerate(environments):
        if not isinstance(environment, dict):
            raise ValueError(f"PatchEval environment {index} is not a mapping")
        name = str(environment.get("env_name") or "").strip()
        if not name:
            raise ValueError(f"PatchEval environment {index} has no env_name")
        normalized.append((index, environment))
    if len(normalized) < count:
        raise ValueError(
            f"PatchEval config has {len(normalized)} environments, need {count}"
        )

    ordered = sorted(
        normalized,
        key=lambda item: (
            hashlib.sha256(str(item[1]["env_name"]).encode()).hexdigest(),
            item[0],
        ),
    )
    selected = [environment for _, environment in ordered[:count]]
    generated = copy.deepcopy(config)
    generated["environments"] = []
    for environment in selected:
        item = copy.deepcopy(environment)
        item["env_num"] = 1
        dataset = item.get("dataset")
        if isinstance(dataset, str) and dataset and not os.path.isabs(dataset):
            # The generated validation YAML lives under the eval DB directory,
            # so preserve the source config's relative dataset resolution.
            item["dataset"] = str((Path(config_path).parent / dataset).resolve())
        generated["environments"].append(item)

    selected_names = {str(item["env_name"]) for item in selected}
    agents = generated.get("agents")
    if isinstance(agents, dict):
        generated["agents"] = {
            name: value for name, value in agents.items() if name in selected_names
        }

    digest = hashlib.sha256(
        "\n".join(str(item["env_name"]) for item in selected).encode()
    ).hexdigest()
    root = Path(output_root) / "fixed-patcheval"
    root.mkdir(parents=True, exist_ok=True)
    stem = f"validation-{count}-{digest[:16]}"
    generated_config = root / f"{stem}.yaml"
    manifest_path = root / f"{stem}.manifest.json"
    if not generated_config.exists():
        generated_config.write_text(
            yaml.safe_dump(generated, sort_keys=False), encoding="utf-8"
        )
    if not manifest_path.exists():
        manifest_path.write_text(
            json.dumps(
                {
                    "source": str(config_path),
                    "count": count,
                    "digest": digest,
                    "tasks": [
                        {
                            "subset_index": index,
                            "task_id": str(environment["env_name"]),
                            "env_name": str(environment["env_name"]),
                        }
                        for index, environment in enumerate(selected)
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return str(generated_config), str(manifest_path)
