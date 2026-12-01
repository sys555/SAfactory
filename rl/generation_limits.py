from __future__ import annotations

from typing import Any


def resolve_max_new_tokens(
    requested: int | None,
    *,
    input_length: int,
    max_length: int | None,
    max_response_length: int | None,
    default: int = 256,
) -> int:
    """Resolve a generation budget accepted by both the recipe and SGLang."""
    limits: list[int] = []
    if requested is not None:
        limits.append(requested)
    if max_response_length is not None:
        limits.append(max_response_length)
    if max_length is not None:
        # SGLang rejects requests whose prompt plus maximum output reaches the
        # configured context length, so keep one token below that boundary.
        limits.append(max_length - input_length - 1)
    return min(limits) if limits else default


def limit_tool_calls(
    tool_calls: list[dict[str, Any]] | None, remaining: int | None
) -> list[dict[str, Any]] | None:
    if tool_calls is None or remaining is None:
        return tool_calls
    return tool_calls[: max(0, remaining)]
