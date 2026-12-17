from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from gateway import app as gateway_app
from gateway.config import GatewayConfig, LLMRouteConfig
from gateway.inference_forwarder import (
    ForwardResult,
    InferenceForwarder,
    StreamForwardContext,
    UpstreamHTTPError,
)
from gateway.llm_router import LLMRouteTarget


class _FakeStorage:
    async def record_telemetry_batch(self, batch) -> None:
        del batch

    async def close(self) -> None:
        return None


def _config() -> GatewayConfig:
    return GatewayConfig(
        storage_type="sqlite",
        storage_config={"db_url": "sqlite://unused.db"},
        request_log_enabled=False,
        default_max_tokens=1234,
        llm_routes={
            "claude-native": LLMRouteConfig(
                base_url="https://anthropic.example/v1",
                api_key="claude-route-key",
            ),
            "gemini-3.7-flash": LLMRouteConfig(
                base_url="https://gemini.example/v1/",
                api_key="gemini-route-key",
            ),
        },
    )


def _anthropic_headers(target, inbound_headers):
    forwarder = object.__new__(InferenceForwarder)
    return forwarder.build_anthropic_headers(target, inbound_headers)


def _gemini_headers(target, inbound_headers):
    forwarder = object.__new__(InferenceForwarder)
    return forwarder.build_gemini_headers(target, inbound_headers)


def test_sessionless_anthropic_messages_and_count_tokens(monkeypatch) -> None:
    forwarded: list[dict] = []

    class FakeForwarder:
        def __init__(self, cfg) -> None:
            del cfg

        def build_anthropic_headers(self, target, inbound_headers):
            return _anthropic_headers(target, inbound_headers)

        async def forward_anthropic_messages(
            self, target, payload, headers, *, query_string=None
        ):
            del target
            forwarded.append(
                {
                    "operation": "messages",
                    "payload": json.loads(json.dumps(payload)),
                    "headers": dict(headers),
                    "query": query_string,
                }
            )
            return ForwardResult(
                body={"type": "message", "content": []},
                status_code=200,
                headers={},
                upstream_latency_ms=1.0,
            )

        async def forward_anthropic_count_tokens(self, target, payload, headers):
            del target
            forwarded.append(
                {
                    "operation": "count_tokens",
                    "payload": json.loads(json.dumps(payload)),
                    "headers": dict(headers),
                }
            )
            return ForwardResult(
                body={"input_tokens": 7},
                status_code=200,
                headers={},
                upstream_latency_ms=1.0,
            )

        def normalize_error(self, exc):
            return InferenceForwarder.normalize_error(
                object.__new__(InferenceForwarder), exc
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(gateway_app, "InferenceForwarder", FakeForwarder)
    app = gateway_app.create_app(_config(), storage=_FakeStorage())

    native_headers = {
        "x-api-key": "arena-principal",
        "anthropic-version": "2023-06-01",
        "anthropic-beta": "claude-code-20250219",
    }
    with TestClient(app) as client:
        messages_response = client.post(
            "/v1/messages?beta=true&preserve=value",
            headers=native_headers,
            json={
                "model": "claude-native",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        count_response = client.post(
            "/v1/messages/count_tokens?beta=true",
            headers=native_headers,
            json={
                "model": "claude-native",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )

    assert messages_response.status_code == 200
    assert count_response.status_code == 200
    assert count_response.json() == {"input_tokens": 7}
    assert forwarded[0]["query"] == "preserve=value"
    assert forwarded[0]["headers"]["x-api-key"] == "claude-route-key"
    assert "arena-principal" not in forwarded[0]["headers"].values()
    assert forwarded[0]["headers"]["anthropic-version"] == "2023-06-01"
    assert forwarded[1]["operation"] == "count_tokens"
    assert "max_tokens" not in forwarded[1]["payload"]
    assert forwarded[1]["headers"]["x-api-key"] == "claude-route-key"


def test_gemini_native_routes_and_preserves_stream_usage(monkeypatch) -> None:
    forwarded: list[dict] = []
    stream = (
        'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}}],'
        '"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2}}\n\n'
    ).encode()

    class FakeContent:
        async def iter_any(self):
            yield stream[:31]
            yield stream[31:]

    class FakeResponse:
        status = 200
        headers = {"content-type": "text/event-stream"}
        content = FakeContent()

        def close(self) -> None:
            return None

    class FakeForwarder:
        def __init__(self, cfg) -> None:
            del cfg

        def build_gemini_headers(self, target, inbound_headers):
            return _gemini_headers(target, inbound_headers)

        async def open_gemini_native_stream(
            self, target, endpoint, payload, headers, *, query_string=None
        ):
            forwarded.append(
                {
                    "operation": "stream",
                    "model": target.route_model,
                    "endpoint": endpoint,
                    "payload": json.loads(json.dumps(payload)),
                    "headers": dict(headers),
                    "query": query_string,
                }
            )
            return StreamForwardContext(
                response=FakeResponse(),
                status_code=200,
                headers=FakeResponse.headers,
                upstream_latency_ms=1.0,
                upstream_started_perf=time.perf_counter(),
            )

        async def forward_gemini_native(
            self, target, endpoint, payload, headers, *, query_string=None
        ):
            forwarded.append(
                {
                    "operation": endpoint.rsplit(":", 1)[-1],
                    "model": target.route_model,
                    "endpoint": endpoint,
                    "payload": json.loads(json.dumps(payload)),
                    "headers": dict(headers),
                    "query": query_string,
                }
            )
            body = {"totalTokens": 5} if endpoint.endswith(":countTokens") else {"candidates": []}
            return ForwardResult(
                body=body,
                status_code=200,
                headers={},
                upstream_latency_ms=1.0,
            )

        def normalize_error(self, exc):
            return InferenceForwarder.normalize_error(
                object.__new__(InferenceForwarder), exc
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(gateway_app, "InferenceForwarder", FakeForwarder)
    app = gateway_app.create_app(_config(), storage=_FakeStorage())

    with TestClient(app) as client:
        stream_response = client.post(
            "/v1beta/models/gemini-3.7-flash:streamGenerateContent"
            "?alt=sse&key=arena-principal",
            headers={
                "x-goog-api-key": "arena-principal",
                "x-goog-api-client": "gemini-cli/1.0",
            },
            json={"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        )
        generate_response = client.post(
            "/v1beta/models/gemini-3.7-flash:generateContent?key=arena-principal",
            headers={"x-goog-api-key": "arena-principal"},
            json={"contents": [{"parts": [{"text": "hello"}]}]},
        )
        count_response = client.post(
            "/v1beta/models/gemini-3.7-flash:countTokens",
            headers={"x-goog-api-key": "arena-principal"},
            json={"contents": [{"parts": [{"text": "hello"}]}]},
        )
        unsupported_response = client.post(
            "/v1beta/models/gemini-3.7-flash:unsupported",
            json={},
        )
        missing_route_response = client.post(
            "/v1beta/models/not-configured:generateContent",
            json={},
        )

    assert stream_response.status_code == 200
    assert stream_response.content == stream
    assert b'"usageMetadata"' in stream_response.content
    assert generate_response.status_code == 200
    assert count_response.json() == {"totalTokens": 5}
    assert unsupported_response.status_code == 404
    assert missing_route_response.status_code == 404

    stream_call, generate_call, count_call = forwarded
    assert stream_call["model"] == "gemini-3.7-flash"
    assert stream_call["query"] == "alt=sse"
    assert stream_call["headers"]["x-goog-api-key"] == "gemini-route-key"
    assert stream_call["headers"]["x-goog-api-client"] == "gemini-cli/1.0"
    assert "arena-principal" not in stream_call["headers"].values()
    assert "model" not in stream_call["payload"]
    assert "max_tokens" not in stream_call["payload"]
    assert generate_call["operation"] == "generateContent"
    assert generate_call["query"] is None
    assert count_call["operation"] == "countTokens"
    assert "max_tokens" not in count_call["payload"]


def test_gemini_native_url_and_header_credential_replacement() -> None:
    target = LLMRouteTarget(
        route_model="gemini-3.7-flash",
        base_url="https://provider.example/v1/",
        api_key="route-key",
    )
    forwarder = object.__new__(InferenceForwarder)

    root = forwarder._gemini_base_url(target.base_url)
    assert root == "https://provider.example"
    assert forwarder._url(
        target,
        "v1beta/models/gemini-3.7-flash:streamGenerateContent",
        query_string="alt=sse",
        base_url=root,
    ) == (
        "https://provider.example/v1beta/models/"
        "gemini-3.7-flash:streamGenerateContent?alt=sse"
    )

    headers = forwarder.build_gemini_headers(
        target,
        {
            "x-goog-api-key": "arena-principal",
            "x-goog-api-client": "gemini-cli/1.0",
        },
    )
    assert headers["x-goog-api-key"] == "route-key"
    assert headers["x-goog-api-client"] == "gemini-cli/1.0"
    assert "arena-principal" not in headers.values()


def test_gemini_forwarder_keeps_successful_native_response(monkeypatch) -> None:
    target = LLMRouteTarget(
        route_model="gemini-3.7-flash",
        base_url="https://native.example/v1",
        api_key="route-key",
    )
    native_body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "native"}]}}],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1},
    }
    calls = 0

    async def fake_forward(*args, **kwargs):
        nonlocal calls
        del args, kwargs
        calls += 1
        return ForwardResult(
            body=native_body,
            status_code=200,
            headers={},
            upstream_latency_ms=1.0,
        )

    forwarder = object.__new__(InferenceForwarder)
    monkeypatch.setattr(forwarder, "_forward_json", fake_forward)
    result = asyncio.run(
        forwarder.forward_gemini_native(
            target,
            "v1beta/models/gemini-3.7-flash:generateContent",
            {"contents": []},
            {"x-goog-api-key": "route-key"},
        )
    )

    assert calls == 1
    assert result.body is native_body


@pytest.mark.parametrize("model", ["gemini-3.5-flash", "gemini-3.7-flash"])
def test_gemini_generate_falls_back_to_openai_chat_for_unsupported_model(
    monkeypatch, model
) -> None:
    target = LLMRouteTarget(
        route_model=model,
        base_url="https://composite.example/v1",
        api_key="route-key",
    )
    payload = {
        "systemInstruction": {"parts": [{"text": "Be concise."}]},
        "contents": [
            {"role": "user", "parts": [{"text": "inspect host"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "name": "run_command",
                            "args": {"command": "id"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "run_command",
                            "response": {"output": "uid=1000"},
                        }
                    }
                ],
            },
        ],
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "run_command",
                        "description": "Run a command",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}},
                            "required": ["command"],
                        },
                    }
                ]
            }
        ],
        "toolConfig": {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["run_command"],
            }
        },
        "generationConfig": {"maxOutputTokens": 128, "temperature": 0.2},
    }
    calls: list[dict] = []

    async def fake_forward(target_arg, endpoint, body, headers, **kwargs):
        calls.append(
            {
                "target": target_arg,
                "endpoint": endpoint,
                "body": body,
                "headers": headers,
                "kwargs": kwargs,
            }
        )
        if len(calls) == 1:
            raise UpstreamHTTPError(
                404,
                {
                    "error": {
                        "code": "model_not_supported",
                        "message": f"model {model} is not supported for generateContent",
                    }
                },
                upstream_latency_ms=2.0,
            )
        return ForwardResult(
            body={
                "id": "chatcmpl-1",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_command",
                                        "arguments": '{"command":"whoami"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 4,
                    "total_tokens": 15,
                },
            },
            status_code=200,
            headers={"x-request-id": "fallback-1"},
            upstream_latency_ms=3.0,
        )

    forwarder = object.__new__(InferenceForwarder)
    monkeypatch.setattr(forwarder, "_forward_json", fake_forward)
    result = asyncio.run(
        forwarder.forward_gemini_native(
            target,
            f"v1beta/models/{model}:generateContent",
            payload,
            {"x-goog-api-key": "route-key"},
        )
    )

    assert [call["endpoint"] for call in calls] == [
        f"v1beta/models/{model}:generateContent",
        "chat/completions",
    ]
    fallback = calls[1]
    assert fallback["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer route-key",
    }
    assert fallback["body"]["model"] == model
    assert fallback["body"]["messages"][0] == {
        "role": "system",
        "content": "Be concise.",
    }
    assert fallback["body"]["messages"][2]["tool_calls"][0]["function"][
        "name"
    ] == "run_command"
    assert fallback["body"]["messages"][3]["role"] == "tool"
    assert fallback["body"]["messages"][3]["tool_call_id"] == "call_1_0"
    assert fallback["body"]["tools"][0]["function"]["name"] == "run_command"
    assert fallback["body"]["tool_choice"] == {
        "type": "function",
        "function": {"name": "run_command"},
    }
    assert fallback["body"]["max_tokens"] == 128
    assert result.upstream_latency_ms == 5.0
    assert result.body["candidates"][0]["finishReason"] == "STOP"
    assert result.body["candidates"][0]["content"]["parts"] == [
        {
            "functionCall": {
                "name": "run_command",
                "args": {"command": "whoami"},
            }
        }
    ]
    assert result.body["usageMetadata"] == {
        "promptTokenCount": 11,
        "candidatesTokenCount": 4,
        "totalTokenCount": 15,
    }


def test_gemini_count_tokens_falls_back_to_openai_prompt_usage(monkeypatch) -> None:
    target = LLMRouteTarget(
        route_model="gemini-3.5-flash",
        base_url="https://composite.example/v1",
        api_key="route-key",
    )
    calls: list[tuple[str, dict]] = []

    async def fake_forward(target_arg, endpoint, body, headers, **kwargs):
        del target_arg, headers, kwargs
        calls.append((endpoint, body))
        if len(calls) == 1:
            raise UpstreamHTTPError(
                404,
                {"error": {"code": "model_not_found", "message": "unknown model"}},
                upstream_latency_ms=1.0,
            )
        return ForwardResult(
            body={
                "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": 17,
                    "completion_tokens": 1,
                    "total_tokens": 18,
                },
            },
            status_code=200,
            headers={},
            upstream_latency_ms=1.0,
        )

    forwarder = object.__new__(InferenceForwarder)
    monkeypatch.setattr(forwarder, "_forward_json", fake_forward)
    result = asyncio.run(
        forwarder.forward_gemini_native(
            target,
            "v1beta/models/gemini-3.5-flash:countTokens",
            {"contents": [{"parts": [{"text": "count me"}]}]},
            {"x-goog-api-key": "route-key"},
        )
    )

    assert calls[1][0] == "chat/completions"
    assert calls[1][1]["stream"] is False
    assert calls[1][1]["max_tokens"] == 1
    assert result.body == {"totalTokens": 17}


def test_gemini_stream_fallback_converts_openai_sse(monkeypatch) -> None:
    target = LLMRouteTarget(
        route_model="gemini-3.7-flash",
        base_url="https://composite.example/v1",
        api_key="route-key",
    )
    upstream_sse = b"".join(
        [
            b'data: {"choices":[{"index":0,"delta":{"content":"checking "},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"run_command","arguments":"{\\"command\\":"}}]},"finish_reason":null}]}\n\n',
            b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"id\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":3,"total_tokens":12}}\n\n',
            b"data: [DONE]\n\n",
        ]
    )

    class FakeContent:
        async def iter_any(self):
            yield upstream_sse[:47]
            yield upstream_sse[47:193]
            yield upstream_sse[193:]

    class FakeResponse:
        status = 200
        headers = {"content-type": "text/event-stream"}
        content = FakeContent()

        def close(self):
            return None

    calls: list[dict] = []

    async def fake_open(target_arg, endpoint, body, headers, **kwargs):
        del target_arg
        calls.append(
            {"endpoint": endpoint, "body": body, "headers": headers, "kwargs": kwargs}
        )
        if len(calls) == 1:
            raise UpstreamHTTPError(
                404,
                {
                    "error": {
                        "message": "model gemini-3.7-flash is not supported for v1beta"
                    }
                },
                upstream_latency_ms=2.0,
            )
        return StreamForwardContext(
            response=FakeResponse(),
            status_code=200,
            headers=FakeResponse.headers,
            upstream_latency_ms=3.0,
            upstream_started_perf=time.perf_counter(),
        )

    async def consume():
        forwarder = object.__new__(InferenceForwarder)
        monkeypatch.setattr(forwarder, "_open_stream", fake_open)
        opened = await forwarder.open_gemini_native_stream(
            target,
            "v1beta/models/gemini-3.7-flash:streamGenerateContent",
            {"contents": [{"parts": [{"text": "inspect"}]}]},
            {"x-goog-api-key": "route-key"},
            query_string="alt=sse",
        )
        chunks = [chunk async for chunk in opened.response.content.iter_any()]
        return opened, b"".join(chunks)

    opened, converted = asyncio.run(consume())
    assert [call["endpoint"] for call in calls] == [
        "v1beta/models/gemini-3.7-flash:streamGenerateContent",
        "chat/completions",
    ]
    assert calls[1]["body"]["stream"] is True
    assert calls[1]["body"]["stream_options"] == {"include_usage": True}
    assert calls[1]["headers"]["Authorization"] == "Bearer route-key"
    assert opened.upstream_latency_ms == 5.0
    assert b'"text":"checking "' in converted
    assert b'"functionCall":{"name":"run_command","args":{"command":"id"}}' in converted
    assert b'"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":3,"totalTokenCount":12}' in converted
    assert b"[DONE]" not in converted


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (404, {"detail": "Not Found"}),
        (404, {"error": {"message": "deployment not found"}}),
        (429, {"error": {"code": "model_not_supported"}}),
        (500, {"error": {"message": "model is not supported"}}),
    ],
)
def test_gemini_fallback_does_not_swallow_other_upstream_errors(
    monkeypatch, status_code, body
) -> None:
    target = LLMRouteTarget(
        route_model="gemini-3.7-flash",
        base_url="https://composite.example/v1",
        api_key="route-key",
    )
    calls = 0

    async def fake_forward(*args, **kwargs):
        nonlocal calls
        del args, kwargs
        calls += 1
        raise UpstreamHTTPError(status_code, body, upstream_latency_ms=1.0)

    forwarder = object.__new__(InferenceForwarder)
    monkeypatch.setattr(forwarder, "_forward_json", fake_forward)
    with pytest.raises(UpstreamHTTPError) as raised:
        asyncio.run(
            forwarder.forward_gemini_native(
                target,
                "v1beta/models/gemini-3.7-flash:generateContent",
                {"contents": []},
                {"x-goog-api-key": "route-key"},
            )
        )
    assert raised.value.status_code == status_code
    assert calls == 1
