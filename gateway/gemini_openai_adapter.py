from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any


def is_model_not_supported_404(status_code: int, body: Any) -> bool:
    if status_code != 404:
        return False
    serialized = json.dumps(body, ensure_ascii=True).lower()
    explicit_codes = (
        "model_not_found",
        "model-not-found",
        "model_not_supported",
        "model-not-supported",
        "unsupported_model",
    )
    if any(code in serialized for code in explicit_codes):
        return True
    return "model" in serialized and any(
        marker in serialized
        for marker in (
            "not supported",
            "unsupported",
            "not found",
            "does not exist",
            "unknown model",
        )
    )


def gemini_request_to_openai(
    payload: dict[str, Any],
    *,
    model: str,
    operation: str,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    system_instruction = payload.get("systemInstruction")
    if isinstance(system_instruction, dict):
        system_text = _text_from_parts(system_instruction.get("parts"))
        if system_text:
            messages.append({"role": "system", "content": system_text})

    pending_tool_ids: dict[str, str] = {}
    for message_index, content in enumerate(payload.get("contents") or []):
        if not isinstance(content, dict):
            continue
        role = "assistant" if content.get("role") == "model" else "user"
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_responses: list[dict[str, Any]] = []
        for part_index, part in enumerate(content.get("parts") or []):
            if not isinstance(part, dict):
                continue
            if isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            function_call = part.get("functionCall")
            if isinstance(function_call, dict) and function_call.get("name"):
                name = str(function_call["name"])
                call_id = str(
                    function_call.get("id") or f"call_{message_index}_{part_index}"
                )
                pending_tool_ids[name] = call_id
                arguments = function_call.get("args", {})
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }
                )
            function_response = part.get("functionResponse")
            if isinstance(function_response, dict) and function_response.get("name"):
                name = str(function_response["name"])
                response = function_response.get("response", {})
                tool_responses.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(
                            function_response.get("id")
                            or pending_tool_ids.get(name)
                            or f"call_{name}"
                        ),
                        "name": name,
                        "content": json.dumps(response, ensure_ascii=False),
                    }
                )

        text = "\n".join(text_parts)
        if role == "assistant":
            assistant: dict[str, Any] = {"role": "assistant", "content": text or None}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            messages.append(assistant)
        elif text:
            messages.append({"role": "user", "content": text})
        messages.extend(tool_responses)

    request: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": operation == "streamGenerateContent",
    }
    if request["stream"]:
        request["stream_options"] = {"include_usage": True}

    generation = payload.get("generationConfig")
    if isinstance(generation, dict):
        mappings = {
            "temperature": "temperature",
            "topP": "top_p",
            "maxOutputTokens": "max_tokens",
            "candidateCount": "n",
            "stopSequences": "stop",
        }
        for gemini_name, openai_name in mappings.items():
            if gemini_name in generation:
                request[openai_name] = generation[gemini_name]

    tools = _openai_tools(payload.get("tools"))
    if tools:
        request["tools"] = tools
        tool_choice = _openai_tool_choice(payload.get("toolConfig"))
        if tool_choice is not None:
            request["tool_choice"] = tool_choice

    if operation == "countTokens":
        request["stream"] = False
        request.pop("stream_options", None)
        request["max_tokens"] = 1
    return request


def openai_response_to_gemini(
    body: dict[str, Any],
    *,
    operation: str,
) -> dict[str, Any]:
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    if operation == "countTokens":
        prompt_tokens = usage.get("prompt_tokens")
        if not isinstance(prompt_tokens, int):
            prompt_tokens = usage.get("total_tokens", 0)
        return {"totalTokens": int(prompt_tokens or 0)}

    candidates: list[dict[str, Any]] = []
    for choice in body.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        parts = _gemini_parts_from_openai_message(message)
        candidate: dict[str, Any] = {
            "index": int(choice.get("index") or 0),
            "content": {"role": "model", "parts": parts},
        }
        finish_reason = _gemini_finish_reason(choice.get("finish_reason"))
        if finish_reason:
            candidate["finishReason"] = finish_reason
        candidates.append(candidate)

    result: dict[str, Any] = {"candidates": candidates}
    usage_metadata = _gemini_usage(usage)
    if usage_metadata:
        result["usageMetadata"] = usage_metadata
    if body.get("model"):
        result["modelVersion"] = body["model"]
    if body.get("id"):
        result["responseId"] = body["id"]
    return result


class GeminiSSEContent:
    def __init__(self, upstream_content: Any):
        self._upstream_content = upstream_content
        self._tool_calls: dict[int, dict[int, dict[str, str]]] = {}
        self._emitted_tools: set[int] = set()

    async def iter_any(self) -> AsyncIterator[bytes]:
        buffer = ""
        async for chunk in self._upstream_content.iter_any():
            buffer += chunk.decode("utf-8", errors="replace")
            buffer = buffer.replace("\r\n", "\n")
            while "\n\n" in buffer:
                event, buffer = buffer.split("\n\n", 1)
                for converted in self._convert_event(event):
                    yield converted
        if buffer.strip():
            for converted in self._convert_event(buffer):
                yield converted
        for choice_index in sorted(self._tool_calls):
            if choice_index not in self._emitted_tools:
                payload = self._tool_payload(choice_index, finish_reason="STOP")
                if payload:
                    yield _sse(payload)

    def _convert_event(self, event: str) -> list[bytes]:
        data_lines = [
            line[5:].lstrip()
            for line in event.splitlines()
            if line.startswith("data:")
        ]
        if not data_lines:
            return []
        data = "\n".join(data_lines)
        if data == "[DONE]":
            return []
        try:
            chunk = json.loads(data)
        except ValueError:
            return []
        if not isinstance(chunk, dict):
            return []

        converted: list[bytes] = []
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            choice_index = int(choice.get("index") or 0)
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            parts: list[dict[str, Any]] = []
            content = delta.get("content")
            if isinstance(content, str) and content:
                parts.append({"text": content})
            self._collect_tool_deltas(choice_index, delta.get("tool_calls"))
            finish_reason = _gemini_finish_reason(choice.get("finish_reason"))
            if finish_reason and choice_index not in self._emitted_tools:
                parts.extend(self._tool_parts(choice_index))
                self._emitted_tools.add(choice_index)
            if parts or finish_reason:
                candidate: dict[str, Any] = {
                    "index": choice_index,
                    "content": {"role": "model", "parts": parts},
                }
                if finish_reason:
                    candidate["finishReason"] = finish_reason
                converted.append(_sse({"candidates": [candidate]}))

        usage = chunk.get("usage")
        usage_metadata = _gemini_usage(usage if isinstance(usage, dict) else {})
        if usage_metadata:
            converted.append(_sse({"usageMetadata": usage_metadata}))
        return converted

    def _collect_tool_deltas(self, choice_index: int, raw_tool_calls: Any) -> None:
        if not isinstance(raw_tool_calls, list):
            return
        calls = self._tool_calls.setdefault(choice_index, {})
        for raw in raw_tool_calls:
            if not isinstance(raw, dict):
                continue
            tool_index = int(raw.get("index") or 0)
            call = calls.setdefault(tool_index, {"name": "", "arguments": ""})
            function = raw.get("function") if isinstance(raw.get("function"), dict) else {}
            if function.get("name"):
                call["name"] += str(function["name"])
            if function.get("arguments"):
                call["arguments"] += str(function["arguments"])

    def _tool_parts(self, choice_index: int) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for call in self._tool_calls.get(choice_index, {}).values():
            if not call["name"]:
                continue
            try:
                arguments = json.loads(call["arguments"] or "{}")
            except ValueError:
                arguments = {"value": call["arguments"]}
            parts.append(
                {"functionCall": {"name": call["name"], "args": arguments}}
            )
        return parts

    def _tool_payload(
        self, choice_index: int, *, finish_reason: str
    ) -> dict[str, Any] | None:
        parts = self._tool_parts(choice_index)
        if not parts:
            return None
        self._emitted_tools.add(choice_index)
        return {
            "candidates": [
                {
                    "index": choice_index,
                    "content": {"role": "model", "parts": parts},
                    "finishReason": finish_reason,
                }
            ]
        }


class GeminiSSEClientResponse:
    def __init__(self, response: Any):
        self._response = response
        self.status = response.status
        self.headers = {**dict(response.headers), "content-type": "text/event-stream"}
        self.content = GeminiSSEContent(response.content)

    def close(self) -> None:
        self._response.close()


def _text_from_parts(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    return "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )


def _openai_tools(raw_tools: Any) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    if not isinstance(raw_tools, list):
        return tools
    for group in raw_tools:
        if not isinstance(group, dict):
            continue
        for declaration in group.get("functionDeclarations") or []:
            if not isinstance(declaration, dict) or not declaration.get("name"):
                continue
            function: dict[str, Any] = {"name": declaration["name"]}
            if declaration.get("description") is not None:
                function["description"] = declaration["description"]
            parameters = declaration.get("parameters")
            if parameters is None:
                parameters = declaration.get("parametersJsonSchema")
            if parameters is not None:
                function["parameters"] = parameters
            tools.append({"type": "function", "function": function})
    return tools


def _openai_tool_choice(tool_config: Any) -> Any:
    if not isinstance(tool_config, dict):
        return None
    calling = tool_config.get("functionCallingConfig")
    if not isinstance(calling, dict):
        return None
    mode = str(calling.get("mode") or "AUTO").upper()
    if mode == "NONE":
        return "none"
    allowed = calling.get("allowedFunctionNames")
    if mode == "ANY" and isinstance(allowed, list) and len(allowed) == 1:
        return {"type": "function", "function": {"name": str(allowed[0])}}
    if mode == "ANY":
        return "required"
    return "auto"


def _gemini_parts_from_openai_message(message: dict[str, Any]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    content = message.get("content")
    if isinstance(content, str) and content:
        parts.append({"text": content})
    for tool_call in message.get("tool_calls") or []:
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            continue
        arguments = function.get("arguments", "{}")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {"value": arguments}
        parts.append(
            {
                "functionCall": {
                    "name": function["name"],
                    "args": arguments,
                }
            }
        )
    return parts


def _gemini_finish_reason(reason: Any) -> str | None:
    if not reason:
        return None
    return {
        "stop": "STOP",
        "tool_calls": "STOP",
        "function_call": "STOP",
        "length": "MAX_TOKENS",
        "content_filter": "SAFETY",
    }.get(str(reason), str(reason).upper())


def _gemini_usage(usage: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    mappings = {
        "prompt_tokens": "promptTokenCount",
        "completion_tokens": "candidatesTokenCount",
        "total_tokens": "totalTokenCount",
    }
    for openai_name, gemini_name in mappings.items():
        value = usage.get(openai_name)
        if isinstance(value, int):
            result[gemini_name] = value
    if "totalTokenCount" not in result and result:
        result["totalTokenCount"] = result.get("promptTokenCount", 0) + result.get(
            "candidatesTokenCount", 0
        )
    return result


def _sse(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'), ensure_ascii=False)}\n\n".encode()
