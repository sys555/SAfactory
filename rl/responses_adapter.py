"""Translate the OpenAI Responses wire format to the chat-template format.

The Coding Agent uses Codex's Responses API, while the rollout model and
TrajectoryMaskBuilder consume OpenAI-style chat messages and function tools.
Keep the protocol conversion here so online generation and DB replay use the
same canonical representation.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any, Iterable


class ResponsesProtocolError(ValueError):
    pass


def flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        kind = block.get("type")
        if kind in {"text", "input_text", "output_text"}:
            parts.append(str(block.get("text") or ""))
        elif kind in {"image", "image_url", "input_image"}:
            parts.append("[image omitted]")
        elif "content" in block:
            parts.append(flatten_content(block.get("content")))
        elif "text" in block:
            parts.append(str(block.get("text") or ""))
    return "\n".join(part for part in parts if part)


def arguments_as_dict(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return {"_raw_arguments": arguments}
        return parsed if isinstance(parsed, dict) else {"_raw_arguments": arguments}
    return {"_raw_arguments": str(arguments)}


def iter_tool_specs(
    tools: Iterable[dict[str, Any]] | None,
    namespace: str | None = None,
):
    for tool in tools or []:
        kind = tool.get("type", "function")
        if kind == "namespace":
            name = str(tool.get("name") or "").strip()
            if not name:
                raise ResponsesProtocolError("Responses namespace tool is missing name")
            yield from iter_tool_specs(tool.get("tools"), name)
        elif kind in {"function", "custom"}:
            name = str(tool.get("name") or "").strip()
            if not name:
                raise ResponsesProtocolError("Responses tool is missing name")
            yield (f"{namespace}.{name}" if namespace else name), tool, namespace
        else:
            raise ResponsesProtocolError(f"Unsupported Responses tool type: {kind}")


def translate_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    translated = []
    for name, tool, _namespace in iter_tool_specs(tools):
        description = str(tool.get("description") or "")
        if tool.get("type") == "custom":
            description += "\nPass the tool's raw text as the input string."
            if tool.get("format"):
                description += "\nInput format: " + json.dumps(
                    tool["format"], ensure_ascii=False
                )
            parameters = {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            }
        else:
            parameters = tool.get("parameters") or {
                "type": "object",
                "properties": {},
            }
        translated.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )
    return translated or None


def _canonical_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "arguments": arguments_as_dict(arguments)},
    }


def translate_input(
    items: str | list[dict[str, Any]],
    instructions: str | None = None,
) -> list[dict[str, Any]]:
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    if not isinstance(items, list):
        raise ResponsesProtocolError("Responses input must be a string or list")

    messages: list[dict[str, Any]] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})
    assistant: dict[str, Any] | None = None
    call_order: list[str] = []
    results: dict[str, str] = {}

    def flush() -> None:
        nonlocal assistant, call_order, results
        if assistant is not None:
            messages.append(assistant)
        for call_id in call_order:
            if call_id in results:
                messages.append({"role": "tool", "content": results.pop(call_id)})
        if results:
            raise ResponsesProtocolError("Tool output has no matching call_id")
        assistant, call_order, results = None, [], {}

    for item in items:
        if not isinstance(item, dict):
            raise ResponsesProtocolError("Responses input items must be objects")
        kind = item.get("type", "message")
        if kind == "reasoning":
            continue
        if kind in {"function_call_output", "custom_tool_call_output"}:
            call_id = str(item.get("call_id") or "")
            if not call_id or call_id in results or call_id not in call_order:
                raise ResponsesProtocolError("Duplicate or unknown tool output call_id")
            results[call_id] = flatten_content(item.get("output"))
            continue
        if results:
            flush()
        if kind in {"function_call", "custom_tool_call"}:
            if assistant is None:
                assistant = {"role": "assistant", "content": ""}
            name = str(item.get("name") or "")
            if item.get("namespace"):
                name = f"{item['namespace']}.{name}"
            arguments = (
                {"input": item.get("input", "")}
                if kind == "custom_tool_call"
                else item.get("arguments")
            )
            assistant.setdefault("tool_calls", []).append(
                _canonical_tool_call(name, arguments)
            )
            call_id = str(item.get("call_id") or "")
            if not call_id:
                raise ResponsesProtocolError("Responses tool call is missing call_id")
            call_order.append(call_id)
        elif kind == "message":
            role = item.get("role")
            content = flatten_content(item.get("content"))
            if role == "assistant":
                if assistant is None:
                    assistant = {"role": "assistant", "content": ""}
                assistant["content"] += content
            elif role in {"system", "developer", "user"}:
                flush()
                if role in {"system", "developer"}:
                    if not messages:
                        messages.append({"role": "system", "content": content})
                    elif len(messages) == 1 and messages[0]["role"] == "system":
                        messages[0]["content"] += "\n\n" + content
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"<{role}_message>\n{content}\n</{role}_message>"
                                ),
                            }
                        )
                else:
                    messages.append({"role": role, "content": content})
            else:
                raise ResponsesProtocolError(
                    f"Unsupported Responses message role: {role}"
                )
        else:
            raise ResponsesProtocolError(f"Unsupported Responses input type: {kind}")
    flush()
    return messages


def manager_message(
    content: str | None, tool_calls: list[dict[str, Any]] | None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        message["tool_calls"] = [
            _canonical_tool_call(
                str((call.get("function") or {}).get("name") or "tool"),
                (call.get("function") or {}).get("arguments"),
            )
            for call in tool_calls
        ]
    return message


def output_items(
    content: str | None,
    tool_calls: list[dict[str, Any]] | None,
    tools: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    specs = {
        name: (tool, namespace) for name, tool, namespace in iter_tool_specs(tools)
    }
    output: list[dict[str, Any]] = []
    if content or not tool_calls:
        output.append(
            {
                "type": "message",
                "id": f"msg_{secrets.token_hex(12)}",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": content or "",
                        "annotations": [],
                    }
                ],
            }
        )
    for call in tool_calls or []:
        function = call.get("function") or {}
        flattened_name = str(function.get("name") or "tool")
        tool, namespace = specs.get(
            flattened_name,
            ({"name": flattened_name, "type": "function"}, None),
        )
        item: dict[str, Any] = {
            "id": f"fc_{secrets.token_hex(12)}",
            "call_id": f"call_{secrets.token_hex(12)}",
            "name": tool["name"],
        }
        if namespace:
            item["namespace"] = namespace
        arguments = arguments_as_dict(function.get("arguments"))
        if tool.get("type") == "custom":
            item.update(
                type="custom_tool_call",
                input=str(arguments.get("input") or ""),
            )
        else:
            item.update(
                type="function_call",
                status="completed",
                arguments=json.dumps(arguments, ensure_ascii=False),
            )
        output.append(item)
    return output


def build_response(
    *,
    model: str,
    output: list[dict[str, Any]],
    input_tokens: int,
    output_tokens: int,
    finish_reason: str,
    weight_version: Any = None,
) -> dict[str, Any]:
    status = "incomplete" if finish_reason == "length" else "completed"
    return {
        "id": f"resp_{secrets.token_hex(12)}",
        "object": "response",
        "created_at": int(time.time()),
        "model": model,
        "status": status,
        "output": output,
        "error": None,
        "incomplete_details": (
            {"reason": "max_output_tokens"} if status == "incomplete" else None
        ),
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "metadata": {"weight_version": weight_version},
    }


def response_sse_events(response: dict[str, Any]) -> Iterable[str]:
    sequence = 0

    def emit(kind: str, **data: Any) -> str:
        nonlocal sequence
        payload = {"type": kind, "sequence_number": sequence, **data}
        sequence += 1
        return f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    yield emit(
        "response.created",
        response={**response, "status": "in_progress", "output": [], "usage": None},
    )
    for index, item in enumerate(response["output"]):
        common = {"item_id": item["id"], "output_index": index}
        field = "arguments" if item["type"] == "function_call" else "input"
        initial = {**item, "status": "in_progress"}
        initial["content" if item["type"] == "message" else field] = (
            [] if item["type"] == "message" else ""
        )
        yield emit("response.output_item.added", output_index=index, item=initial)
        if item["type"] == "message":
            part = item["content"][0]
            yield emit(
                "response.content_part.added",
                **common,
                content_index=0,
                part={**part, "text": ""},
            )
            yield emit(
                "response.output_text.delta",
                **common,
                content_index=0,
                delta=part["text"],
            )
            yield emit(
                "response.output_text.done",
                **common,
                content_index=0,
                text=part["text"],
            )
            yield emit(
                "response.content_part.done",
                **common,
                content_index=0,
                part=part,
            )
        else:
            prefix = (
                "response.function_call_arguments"
                if field == "arguments"
                else "response.custom_tool_call_input"
            )
            yield emit(f"{prefix}.delta", **common, delta=item[field])
            yield emit(f"{prefix}.done", **common, **{field: item[field]})
        yield emit("response.output_item.done", output_index=index, item=item)
    # Gateway reads top-level metadata from stream events.
    yield emit(
        f"response.{response['status']}",
        response=response,
        metadata=response.get("metadata"),
    )
    yield "data: [DONE]\n\n"


def stored_response_output(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError as exc:
            raise ResponsesProtocolError("Invalid stored Responses output") from exc
    if isinstance(response, list):
        return [item for item in response if isinstance(item, dict)]
    if not isinstance(response, dict):
        return []
    output = response.get("output")
    if isinstance(output, list):
        return [item for item in output if isinstance(item, dict)]
    if response.get("type") in {
        "message",
        "function_call",
        "custom_tool_call",
    }:
        return [response]
    return []


def stored_step_messages(
    request: Any,
    response: Any,
    fallback_messages: Any = None,
) -> list[dict[str, Any]]:
    """Rebuild canonical chat messages from one persisted Responses step."""
    if isinstance(request, str):
        try:
            request = json.loads(request)
        except json.JSONDecodeError:
            request = None

    if isinstance(request, dict):
        input_items = request.get("input", [])
        instructions = request.get("instructions")
    else:
        input_items = fallback_messages
        instructions = None
        # Older sqlite telemetry wrapped the entire Responses input list as
        # the content of one synthetic user message.
        if (
            isinstance(input_items, list)
            and len(input_items) == 1
            and isinstance(input_items[0], dict)
            and input_items[0].get("role") == "user"
            and isinstance(input_items[0].get("content"), list)
        ):
            input_items = input_items[0]["content"]

    if isinstance(input_items, dict):
        input_items = [input_items]
    if isinstance(input_items, str):
        input_items = [{"role": "user", "content": input_items}]
    if not isinstance(input_items, list):
        input_items = []

    combined = list(input_items)
    combined.extend(stored_response_output(response))
    return translate_input(combined, instructions)
