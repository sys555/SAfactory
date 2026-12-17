"""Compatibility patch for SGLang Responses usage schemas.

The evaluation image combines an SGLang response builder that emits only
``cached_tokens`` with a schema that also requires ``cache_write_tokens``.
Patch the event constructor at the boundary and default that unsupported
metric to zero.
"""

from __future__ import annotations

from typing import Any


def add_cache_write_tokens(value: Any) -> Any:
    if isinstance(value, dict):
        details = value.get("input_tokens_details")
        if isinstance(details, dict):
            details.setdefault("cache_write_tokens", 0)
        for nested in value.values():
            add_cache_write_tokens(nested)
    elif isinstance(value, list):
        for nested in value:
            add_cache_write_tokens(nested)
    return value


def install() -> None:
    from sglang.srt.entrypoints.openai import serving_responses

    event_type = serving_responses.openai_responses_types.ResponseCompletedEvent
    if getattr(event_type, "_safactory_usage_compat", False):
        return
    original_init = event_type.__init__

    def patched_init(self, *args, **kwargs):
        add_cache_write_tokens(kwargs)
        original_init(self, *args, **kwargs)

    event_type.__init__ = patched_init
    event_type._safactory_usage_compat = True


install()
