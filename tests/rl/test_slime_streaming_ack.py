from __future__ import annotations

import ast
from pathlib import Path


SLIME_GENERATOR = Path(__file__).parents[2] / "rl" / "slime_generator.py"


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def test_streaming_batch_is_processed_and_acked_before_next_fetch() -> None:
    tree = ast.parse(SLIME_GENERATOR.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name == "generate_rollout_async"
    )

    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(function):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
    fetch_calls = [node for node in calls if _call_name(node) == "get_rollout_data"]
    add_calls = [node for node in calls if _call_name(node) == "add_samples"]
    ack_calls = [
        node
        for node in calls
        if _call_name(node) == "post"
        and any(
            isinstance(value, ast.Constant)
            and isinstance(value.value, str)
            and "/ack_rollout_data" in value.value
            for value in ast.walk(node)
        )
    ]

    assert len(fetch_calls) == 1
    assert len(add_calls) == 1
    assert len(ack_calls) == 1

    fetch = fetch_calls[0]
    streaming_add = add_calls[0]
    ack = ack_calls[0]
    assert fetch.lineno < streaming_add.lineno < ack.lineno

    loop_depth = 0
    current: ast.AST | None = fetch
    while current in parents:
        current = parents[current]
        if isinstance(current, (ast.For, ast.AsyncFor, ast.While)):
            loop_depth += 1
    assert loop_depth == 1
