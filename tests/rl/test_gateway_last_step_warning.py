from gateway.app import _append_last_step_warning


def test_warning_is_added_to_last_tool_result_only_at_limit() -> None:
    messages = [
        {"role": "user", "content": "Solve the task"},
        {"role": "tool", "tool_call_id": "call_1", "content": "command output"},
    ]
    payload = {"messages": messages}

    _append_last_step_warning(payload, step_index=63, max_steps=64, warning="Submit now")
    assert payload["messages"] == messages

    _append_last_step_warning(payload, step_index=64, max_steps=64, warning="Submit now")
    assert payload["messages"][-1]["content"] == "command output\n\nSubmit now"
    assert messages[-1]["content"] == "command output"


def test_warning_uses_user_message_when_no_tool_result_is_available() -> None:
    payload = {"messages": [{"role": "user", "content": "Solve the task"}]}

    _append_last_step_warning(payload, step_index=64, max_steps=64, warning="Submit now")

    assert payload["messages"][-1] == {"role": "user", "content": "Submit now"}


def test_warning_is_disabled_without_configuration() -> None:
    payload = {"messages": [{"role": "tool", "content": "command output"}]}

    _append_last_step_warning(payload, step_index=64, max_steps=64, warning=None)

    assert payload["messages"][-1]["content"] == "command output"
