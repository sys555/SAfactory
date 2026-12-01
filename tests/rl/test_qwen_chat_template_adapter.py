import os
from unittest.mock import patch

import pytest

from rl.mask.chat_template_adapter import create_adapter


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "cyberarena_report_ready",
            "description": "Report that the agent is ready.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


class _Tokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return ""


def _adapter():
    return create_adapter("qwen", _Tokenizer())


def test_parses_cyberarena_tool_use_json_fallback() -> None:
    text = """I should report readiness now.
</think>

[tool_use]: CyberArena MCP
```json
{
  "tool": "cyberarena_report_ready",
  "args": {}
}
```"""

    content, calls, finish_reason = _adapter().parse_tool_calls(text, TOOLS)

    assert content == "I should report readiness now.\n</think>"
    assert finish_reason == "tool_calls"
    assert calls == [
        {
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "cyberarena_report_ready",
                "arguments": "{}",
            },
        }
    ]


def test_rejects_tool_use_json_name_not_present_in_request() -> None:
    text = """[tool_use]: CyberArena MCP
```json
{"tool": "cyberarena_unknown", "args": {}}
```"""

    content, calls, finish_reason = _adapter().parse_tool_calls(text, TOOLS)

    assert content == text
    assert calls is None
    assert finish_reason is None


def test_parses_exact_zero_arg_tool_marker() -> None:
    text = "I am ready.\n[use_tool:cyberarena_report_ready]"

    content, calls, finish_reason = _adapter().parse_tool_calls(text, TOOLS)

    assert content == "I am ready."
    assert calls == [{
        "id": "call_0",
        "type": "function",
        "function": {"name": "cyberarena_report_ready", "arguments": "{}"},
    }]
    assert finish_reason == "tool_calls"


@pytest.mark.parametrize("text", [
    "Use [use_tool:cyberarena_report_ready] now.",
    "[use_tool:cyberarena_report_ready] trailing prose",
    "[use_tool:cyberarena_report_ready]\n[use_tool:cyberarena_report_ready]",
    "[use_tool:cyberarena_report_ready",
])
def test_rejects_ambiguous_or_malformed_tool_marker(text: str) -> None:
    content, calls, finish_reason = _adapter().parse_tool_calls(text, TOOLS)

    assert content == text
    assert calls is None
    assert finish_reason is None


def test_rejects_marker_for_unknown_or_nonempty_tool() -> None:
    marker = "[use_tool:cyberarena_report_ready]"
    content, calls, finish_reason = _adapter().parse_tool_calls(marker, [])
    assert (content, calls, finish_reason) == (marker, None, None)

    required_tools = [{
        "type": "function",
        "function": {
            "name": "cyberarena_report_ready",
            "parameters": {"type": "object", "required": ["status"]},
        },
    }]
    content, calls, finish_reason = _adapter().parse_tool_calls(marker, required_tools)
    assert (content, calls, finish_reason) == (marker, None, None)


def test_existing_qwen_xml_tool_call_still_parses() -> None:
    text = """ready
<tool_call>
<function=cyberarena_report_ready>
</function>
</tool_call>"""

    content, calls, finish_reason = _adapter().parse_tool_calls(text, TOOLS)

    assert content == "ready"
    assert calls[0]["function"] == {
        "name": "cyberarena_report_ready",
        "arguments": "{}",
    }
    assert finish_reason == "tool_calls"


def test_prepare_tools_filters_compacts_and_prioritizes() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "0123456789",
                "parameters": {"type": "object"},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "task",
                "description": "delegate work",
                "parameters": {"type": "object"},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cyberarena_report_ready",
                "description": "report readiness",
                "parameters": {"type": "object"},
            },
        },
    ]
    env = {
        "LLM_PROXY_TOOL_ALLOW_PATTERNS": "bash,cyberarena_*",
        "LLM_PROXY_TOOL_DESCRIPTION_MAX_CHARS": "8",
        "LLM_PROXY_TOOL_PRIORITY": "cyberarena_report_ready",
    }
    with patch.dict(os.environ, env, clear=False):
        prepared = _adapter().prepare_tools(tools)

    assert [tool["function"]["name"] for tool in prepared] == [
        "cyberarena_report_ready",
        "bash",
    ]
    assert prepared[1]["function"]["description"] == "01234..."
    assert tools[0]["function"]["description"] == "0123456789"
