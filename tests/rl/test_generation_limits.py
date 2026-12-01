from rl.generation_limits import limit_tool_calls, resolve_max_new_tokens


def test_caps_codex_output_at_recipe_response_limit() -> None:
    assert resolve_max_new_tokens(
        253_492,
        input_length=8_652,
        max_length=262_144,
        max_response_length=131_072,
    ) == 131_072


def test_reserves_one_token_below_sglang_context_boundary() -> None:
    assert resolve_max_new_tokens(
        20_000,
        input_length=9_000,
        max_length=10_000,
        max_response_length=2_000,
    ) == 999


def test_uses_configured_limits_when_client_omits_max_tokens() -> None:
    assert resolve_max_new_tokens(
        None,
        input_length=1_000,
        max_length=10_000,
        max_response_length=4_000,
    ) == 4_000


def test_uses_default_without_configured_limits() -> None:
    assert resolve_max_new_tokens(
        None,
        input_length=1_000,
        max_length=None,
        max_response_length=None,
    ) == 256


def test_tool_calls_do_not_exceed_remaining_step_budget() -> None:
    calls = [{"id": "one"}, {"id": "two"}, {"id": "three"}]
    assert limit_tool_calls(calls, 2) == calls[:2]
    assert limit_tool_calls(calls, 0) == []
    assert limit_tool_calls(calls, None) == calls


def test_missing_tool_calls_remain_none_with_step_budget() -> None:
    assert limit_tool_calls(None, 64) is None
    assert limit_tool_calls(None, 0) is None
