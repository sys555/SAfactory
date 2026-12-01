from __future__ import annotations

import json

import pytest

from rl.responses_adapter import (
    ResponsesProtocolError,
    build_response,
    manager_message,
    output_items,
    response_sse_events,
    stored_step_messages,
    translate_input,
    translate_tools,
)


def test_translate_codex_history_preserves_tool_call_order() -> None:
    items = [
        {"role": "developer", "content": "Follow the repository rules."},
        {"role": "user", "content": [{"type": "input_text", "text": "Fix it"}]},
        {
            "type": "function_call",
            "call_id": "call_a",
            "name": "shell",
            "arguments": '{"command":"pwd"}',
        },
        {
            "type": "function_call",
            "call_id": "call_b",
            "name": "shell",
            "arguments": '{"command":"ls"}',
        },
        {"type": "function_call_output", "call_id": "call_b", "output": "b"},
        {"type": "function_call_output", "call_id": "call_a", "output": "a"},
    ]

    assert translate_input(items, "Base instruction") == [
        {
            "role": "system",
            "content": "Base instruction\n\nFollow the repository rules.",
        },
        {"role": "user", "content": "Fix it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": {"command": "pwd"},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "shell",
                        "arguments": {"command": "ls"},
                    },
                },
            ],
        },
        {"role": "tool", "content": "a"},
        {"role": "tool", "content": "b"},
    ]


def test_custom_tool_round_trip_matches_manager_message() -> None:
    wire_tools = [
        {
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch",
            "format": {"type": "grammar", "syntax": "lark"},
        }
    ]
    chat_tools = translate_tools(wire_tools)
    assert chat_tools[0]["function"]["name"] == "apply_patch"
    assert chat_tools[0]["function"]["parameters"]["required"] == ["input"]

    calls = [
        {
            "type": "function",
            "function": {
                "name": "apply_patch",
                "arguments": {"input": "*** Begin Patch"},
            },
        }
    ]
    output = output_items(None, calls, wire_tools)
    assert output[0]["type"] == "custom_tool_call"
    assert output[0]["input"] == "*** Begin Patch"

    echoed = translate_input(
        output
        + [
            {
                "type": "custom_tool_call_output",
                "call_id": output[0]["call_id"],
                "output": "Done!",
            }
        ]
    )
    assert echoed[0] == manager_message(None, calls)
    assert echoed[1] == {"role": "tool", "content": "Done!"}


def test_unknown_tool_output_is_rejected() -> None:
    with pytest.raises(ResponsesProtocolError, match="unknown tool output"):
        translate_input(
            [
                {
                    "type": "function_call_output",
                    "call_id": "missing",
                    "output": "nope",
                }
            ]
        )


def test_response_stream_has_codex_events_and_weight_version() -> None:
    response = build_response(
        model="qwen",
        output=output_items("done", None, None),
        input_tokens=10,
        output_tokens=2,
        finish_reason="stop",
        weight_version=7,
    )
    events = list(response_sse_events(response))

    assert any("event: response.output_text.delta" in event for event in events)
    completed = next(event for event in events if "event: response.completed" in event)
    payload = json.loads(
        next(line[6:] for line in completed.splitlines() if line.startswith("data: "))
    )
    assert payload["response"]["status"] == "completed"
    assert payload["metadata"]["weight_version"] == 7
    assert events[-1] == "data: [DONE]\n\n"


def test_stored_responses_step_rebuilds_training_history() -> None:
    request = {
        "instructions": "Be concise.",
        "input": [
            {"role": "user", "content": "List files"},
            {
                "type": "function_call",
                "call_id": "call_old",
                "name": "shell",
                "arguments": '{"command":"pwd"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_old",
                "output": "/repo",
            },
        ],
    }
    response = {
        "object": "response",
        "output": [
            {
                "type": "function_call",
                "call_id": "call_new",
                "name": "shell",
                "arguments": '{"command":"ls"}',
            }
        ],
    }

    messages = stored_step_messages(json.dumps(request), json.dumps(response))

    assert messages[0] == {"role": "system", "content": "Be concise."}
    assert messages[1] == {"role": "user", "content": "List files"}
    assert messages[3] == {"role": "tool", "content": "/repo"}
    assert messages[-1]["tool_calls"][0]["function"] == {
        "name": "shell",
        "arguments": {"command": "ls"},
    }
