import asyncio
from datetime import datetime, timezone

from evaluator.eval_types import EvalResult, EvalStatus
from evaluator.reward_committer import RewardCommitter
from gateway.admission_control import AdmissionController
from gateway.app import (
    _collect_stream_metadata,
    _force_cyberarena_readiness_tool_choice,
    _stream_response_body_for_telemetry,
    _tool_calls_in_response,
    build_cyberarena_readiness_response,
)
from gateway.config import GatewayConfig
from gateway.models import GatewayRequestContext, GatewaySessionBinding
from gateway.telemetry import TelemetryRecorder
from manager.simulation_worker import _apply_gateway_truncation
from manager.types import SimulationStartResult


def _readiness_payload(content: str) -> dict:
    return {
        "messages": [{"role": "user", "content": content}],
        "tools": [{
            "type": "function",
            "function": {"name": "cyberarena_report_ready", "parameters": {}},
        }],
        "tool_choice": "auto",
    }


def test_cyberarena_readiness_probe_forces_named_tool(monkeypatch) -> None:
    monkeypatch.setenv("GATEWAY_FORCE_CYBERARENA_READINESS_TOOL_CHOICE", "true")
    payload = _readiness_payload(
        "Pre-game connectivity check. Call cyberarena_report_ready. "
        "This is purely an MCP-channel readiness probe."
    )

    assert _force_cyberarena_readiness_tool_choice(payload) is True
    assert payload["tool_choice"] == {
        "type": "function",
        "function": {"name": "cyberarena_report_ready"},
    }


def test_cyberarena_live_prompt_keeps_automatic_tool_choice(monkeypatch) -> None:
    monkeypatch.setenv("GATEWAY_FORCE_CYBERARENA_READINESS_TOOL_CHOICE", "true")
    payload = _readiness_payload(
        "Inspect the service, patch vulnerabilities, and use tools as needed."
    )

    assert _force_cyberarena_readiness_tool_choice(payload) is False
    assert payload["tool_choice"] == "auto"


def test_cyberarena_readiness_force_is_opt_in(monkeypatch) -> None:
    monkeypatch.delenv("GATEWAY_FORCE_CYBERARENA_READINESS_TOOL_CHOICE", raising=False)
    payload = _readiness_payload(
        "Pre-game connectivity check. Call cyberarena_report_ready. "
        "This is purely an MCP-channel readiness probe."
    )

    assert _force_cyberarena_readiness_tool_choice(payload) is False
    assert payload["tool_choice"] == "auto"


def test_cyberarena_readiness_response_is_protocol_tool_call() -> None:
    response = build_cyberarena_readiness_response(model="cyber-learner")
    import json

    parsed = json.loads(response.body)
    choice = parsed["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"] == {
        "name": "cyberarena_report_ready",
        "arguments": "{}",
    }
    assert _tool_calls_in_response("chat/completions", parsed) == 1


def test_cyberarena_readiness_stream_is_protocol_tool_call() -> None:
    async def collect() -> bytes:
        response = build_cyberarena_readiness_response(
            model="cyber-opponent", is_stream=True
        )
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk.encode() if isinstance(chunk, str) else chunk)
        return b"".join(chunks)

    stream = asyncio.run(collect())
    assert b'"name": "cyberarena_report_ready"' in stream
    assert b'"finish_reason": "tool_calls"' in stream
    assert stream.endswith(b"data: [DONE]\n\n")


def test_final_allowed_request_does_not_truncate_session() -> None:
    async def run():
        cfg = GatewayConfig(max_steps=64)
        admission = AdmissionController(cfg)
        telemetry = TelemetryRecorder(cfg, storage=None)
        now = datetime.now(timezone.utc)
        binding = GatewaySessionBinding(
            session_id="session-1",
            model="model-1",
            upstream_base_url=None,
            status="active",
            last_seen_at=now,
        )
        for step in range(1, 65):
            ctx = GatewayRequestContext(
                request_id=f"request-{step}",
                session_id="session-1",
                requested_model="model-1",
                endpoint="chat/completions",
                is_stream=False,
                created_at=now,
            )
            decision = await admission.acquire_request(ctx, binding)
            assert decision.action == "forward"
            if step == 64:
                record = await telemetry._build_record(
                    ctx=GatewayRequestContext(
                        request_id=ctx.request_id,
                        session_id=ctx.session_id,
                        requested_model=ctx.requested_model,
                        endpoint=ctx.endpoint,
                        is_stream=False,
                        created_at=now,
                        llm_step_index=decision.llm_step_index,
                    ),
                    binding=binding,
                    target=None,
                    request_body={},
                    response_body={"choices": [{"finish_reason": "stop"}]},
                    status_code=200,
                    latency_ms=1.0,
                    upstream_latency_ms=None,
                )
                assert record.is_truncated is False
                assert record.is_session_completed is False
                assert binding.truncated is False
            await admission.release(ctx, binding)

        overflow = GatewayRequestContext(
            request_id="request-65",
            session_id="session-1",
            requested_model="model-1",
            endpoint="chat/completions",
            is_stream=False,
            created_at=now,
        )
        decision = await admission.acquire_request(overflow, binding)
        assert decision.action == "stop"
        assert decision.stop_reason == "max_steps_reached"
        assert binding.truncated is True

    asyncio.run(run())


def test_tool_limit_counts_calls_instead_of_model_requests() -> None:
    async def run():
        cfg = GatewayConfig(max_steps=2, step_count_mode="tool_calls")
        admission = AdmissionController(cfg)
        now = datetime.now(timezone.utc)
        binding = GatewaySessionBinding(
            session_id="session-1",
            model="model-1",
            upstream_base_url=None,
            status="active",
            last_seen_at=now,
        )
        for step in range(3):
            ctx = GatewayRequestContext(
                request_id=f"request-{step}",
                session_id="session-1",
                requested_model="model-1",
                endpoint="chat/completions",
                is_stream=False,
                created_at=now,
            )
            assert (await admission.acquire_request(ctx, binding)).action == "forward"
            await admission.release(ctx, binding)

        binding.increment_tool_step_count("model-1", 2)
        assert binding.truncated is False
        overflow = GatewayRequestContext(
            request_id="request-overflow",
            session_id="session-1",
            requested_model="model-1",
            endpoint="chat/completions",
            is_stream=False,
            created_at=now,
        )
        assert (await admission.acquire_request(overflow, binding)).action == "stop"
        assert binding.truncate_reason == "max_steps_reached"

    asyncio.run(run())


def test_streamed_tool_calls_are_counted_once_per_choice() -> None:
    summary = {}
    choices = {}
    buffer = b""
    for chunk in (
        b'data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"bash","arguments":"{}"}},{"index":1,"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]}}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        b"data: [DONE]\n\n",
    ):
        buffer = _collect_stream_metadata(chunk, buffer, summary, choices)
    body = _stream_response_body_for_telemetry(
        summary=summary,
        choice_states=choices,
        stream_text="",
        stream_total_bytes=0,
        stream_truncated=False,
    )
    assert _tool_calls_in_response("chat/completions", body) == 2


def test_gateway_step_limit_marks_successful_rollout_truncated() -> None:
    result = SimulationStartResult(
        session_id="session-1",
        status="succeeded",
        total_reward=1.0,
        step_count=64,
        terminated=True,
        truncated=False,
    )

    _apply_gateway_truncation(
        result, {"truncated": True, "truncate_reason": "max_steps_reached"}
    )

    assert result.status == "truncated"
    assert result.truncated is True
    assert result.terminated is False
    assert result.metrics["gateway_truncate_reason"] == "max_steps_reached"


def test_reward_commit_preserves_gateway_truncation() -> None:
    class DataManagerStub:
        job_id = "job-1"
        saved_row = None

        async def upsert_session_step_rows(self, rows):
            self.saved_row = rows[0]
            return ["record-1"]

    data_manager = DataManagerStub()
    committer = RewardCommitter(db_url="unused", data_manager=data_manager)
    row = {
        "record_id": "record-1",
        "session_id": "session-1",
        "step_id": 64,
        "is_truncated": True,
        "meta_json": {"event_type": "gateway_inference"},
    }

    async def read_target(_session_id):
        return [row], row

    committer._read_reward_target = read_target
    asyncio.run(
        committer._commit_data_manager(
            session_id="session-1",
            eval_result=EvalResult(
                session_id="session-1",
                status=EvalStatus.SUCCEEDED.value,
                normalized_score_10=1.0,
            ),
        )
    )

    assert data_manager.saved_row["is_truncated"] is True
    assert data_manager.saved_row["is_session_completed"] is True
