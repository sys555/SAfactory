import ast
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from rl.swe_smith_eval import (
    prepare_fixed_patcheval_config,
    prepare_fixed_validation_config,
)


ROOT = Path(__file__).resolve().parents[2]


def _function_node(path: Path, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    )


def test_eval_branch_bypasses_training_buffer_assembly() -> None:
    node = _function_node(ROOT / "rl/slime_generator.py", "generate_rollout")
    first_if = next(statement for statement in node.body if isinstance(statement, ast.If))
    assert ast.unparse(first_if.test) == "evaluation"
    assert "_generate_validation_rollout" in ast.unparse(first_if)
    assert "data_buffer" not in ast.unparse(first_if)


def test_validation_uses_isolated_database_and_native_eval_output() -> None:
    node = _function_node(ROOT / "rl/slime_generator.py", "_generate_validation_rollout")
    source = ast.unparse(node)
    assert "'db_url': f'sqlite:///{eval_db}'" in source
    assert "'job_session': f'validation-{invocation_id}'" in source
    assert "RolloutFnEvalOutput" in source
    assert "data_buffer" not in source
    assert "'validation_rollout'" in source


def test_campaign_enables_blocking_eval_without_checkpoint_coupling() -> None:
    for name in ("env.coding_agent_9b_24gpu.sh", "env.coding_agent_27b_96gpu.sh"):
        text = (ROOT / "rl/examples/ppo_campaign_1123" / name).read_text(encoding="utf-8")
        assert 'SAFACTORY_EVAL_INTERVAL="${CODING_PPO_EVAL_INTERVAL:-}"' in text
        assert 'SAFACTORY_EVAL_NUM_TASKS="${CODING_PPO_EVAL_NUM_TASKS:-222}"' in text
        assert "SAVE_INTERVAL" in text


def test_fixed_validation_subset_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"prompt": f"prompt-{i}", "extra_info": {"instance_id": f"task-{i}"}}
                for i in range(8)
            ]
        ),
        source,
    )
    config = tmp_path / "validation.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "environments": [
                    {
                        "env_name": "fixed_eval",
                        "env_num": 1,
                        "dataset": str(source),
                        "dataset_load_mode": "parquet_row_ref",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    generated_a, manifest_a = prepare_fixed_validation_config(
        str(config), str(tmp_path / "out"), 3
    )
    generated_b, manifest_b = prepare_fixed_validation_config(
        str(config), str(tmp_path / "out"), 3
    )
    assert (generated_a, manifest_a) == (generated_b, manifest_b)
    manifest = json.loads(Path(manifest_a).read_text(encoding="utf-8"))
    assert manifest["count"] == 3
    assert len({task["task_id"] for task in manifest["tasks"]}) == 3
    assert len({task["group_id"] for task in manifest["tasks"]}) == 3
    generated = yaml.safe_load(Path(generated_a).read_text(encoding="utf-8"))
    assert pq.read_table(generated["environments"][0]["dataset"]).num_rows == 3


def test_fixed_validation_subset_excludes_train_tasks(tmp_path: Path) -> None:
    train = tmp_path / "train.parquet"
    validation = tmp_path / "validation.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"prompt": "train-1", "extra_info": {"instance_id": "shared"}},
                {"prompt": "train-2", "extra_info": {"instance_id": "train-only"}},
            ]
        ),
        train,
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"prompt": "overlap", "extra_info": {"instance_id": "shared"}},
                {"prompt": "heldout-1", "extra_info": {"instance_id": "heldout-1"}},
                {"prompt": "heldout-2", "extra_info": {"instance_id": "heldout-2"}},
            ]
        ),
        validation,
    )
    config = tmp_path / "validation.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "environments": [
                    {
                        "env_name": "fixed_eval",
                        "env_num": 1,
                        "dataset": str(validation),
                        "dataset_load_mode": "parquet_row_ref",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    generated, manifest_path = prepare_fixed_validation_config(
        str(config), str(tmp_path / "out"), 2, exclude_dataset=str(train)
    )
    generated_rows = pq.read_table(
        yaml.safe_load(Path(generated).read_text(encoding="utf-8"))["environments"][0]["dataset"]
    ).to_pylist()
    assert {row["extra_info"]["instance_id"] for row in generated_rows} == {
        "heldout-1",
        "heldout-2",
    }
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert manifest["excluded_task_count"] == 2


def test_fixed_patcheval_subset_is_deterministic_and_prunes_agents(tmp_path: Path) -> None:
    config = tmp_path / "patcheval.yaml"
    environments = [
        {"env_name": f"patcheval_cve_{index}", "env_num": 1, "dataset": f"task-{index}.jsonl"}
        for index in range(5)
    ]
    config.write_text(
        yaml.safe_dump(
            {
                "environments": environments,
                "agents": {item["env_name"]: {"sandbox": {}} for item in environments},
            }
        ),
        encoding="utf-8",
    )
    generated_a, manifest_a = prepare_fixed_patcheval_config(str(config), str(tmp_path / "out"), 3)
    generated_b, manifest_b = prepare_fixed_patcheval_config(str(config), str(tmp_path / "out"), 3)
    assert (generated_a, manifest_a) == (generated_b, manifest_b)
    generated = yaml.safe_load(Path(generated_a).read_text(encoding="utf-8"))
    assert len(generated["environments"]) == 3
    assert all(item["env_num"] == 1 for item in generated["environments"])
    assert set(generated["agents"]) == {
        item["env_name"] for item in generated["environments"]
    }
    manifest = json.loads(Path(manifest_a).read_text(encoding="utf-8"))
    assert manifest["count"] == 3
    assert len(manifest["tasks"]) == 3
