#!/usr/bin/env python3
"""
LLM Proxy Server

Embedded in the slime_generator process.  Provides a single HTTP endpoint
fronted by the Safactory gateway (docker -> gateway -> llm_proxy -> sglang):

    POST /v1/chat/completions   (session id via X-Safactory-Session-Id header)
    POST /v1/responses          (Codex/Coding Agent)

Training data (tokens, masks, mm_train_inputs) is read directly from the
shared TrajectoryMaskBuilder in memory — no HTTP round-trip needed.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import Any, Optional

# Add rl directory to path for utils import
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from utils import get_env

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

# Add AIEvoBox to path
AIEVOBOX_ROOT = get_env("AIEVOBOX_ROOT")
if AIEVOBOX_ROOT not in sys.path:
    sys.path.insert(0, AIEVOBOX_ROOT)

# Setup logging
LOG_DIR = os.path.join(AIEVOBOX_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "llm_proxy.log")

logger = logging.getLogger("llm_proxy")
logger.setLevel(logging.DEBUG)
logger.propagate = False

# File handler with rotation
file_handler = RotatingFileHandler(
    LOG_FILE, maxBytes=50*1024*1024, backupCount=5, encoding="utf-8"
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
))
logger.addHandler(file_handler)

# Console handler
if os.getenv("LLM_PROXY_ENABLE_CONSOLE_LOG") == "1":
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s"
    ))
    logger.addHandler(console_handler)

logger.info(f"LLM Proxy logging to: {LOG_FILE}")

# Add mask directory to path
MASK_DIR = os.path.join(AIEVOBOX_ROOT, "rl", "mask")
if MASK_DIR not in sys.path:
    sys.path.insert(0, MASK_DIR)

from trajectory_mask_builder import PreparedPrompt, TrajectoryMaskBuilder
from chat_template_adapter import create_adapter
from generation_limits import limit_tool_calls, resolve_max_new_tokens
from responses_adapter import (
    ResponsesProtocolError,
    build_response as build_responses_response,
    manager_message as responses_manager_message,
    output_items as responses_output_items,
    response_sse_events,
    translate_input as translate_responses_input,
    translate_tools as translate_responses_tools,
)

app = FastAPI(title="LLM Proxy Server", debug=True)



def _resolve_proxy_workers() -> int:
    default_workers = min(32, max(8, os.cpu_count() or 8))
    raw = os.getenv("AIEVOBOX_LLM_PROXY_WORKERS")
    if not raw:
        return default_workers
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning(
            "Invalid AIEVOBOX_LLM_PROXY_WORKERS=%r, fallback to default=%d",
            raw,
            default_workers,
        )
        return default_workers


_PROXY_WORKERS = _resolve_proxy_workers()


@app.middleware("http")
async def set_body_size(request: Request, call_next):
    # VLM requests can include base64 images in the prompt.
    request._body_size_limit = 1_073_741_824  # 1GB
    response = await call_next(request)
    return response


class ProxyState:
    """Global state for the proxy server."""

    def __init__(self):
        self.tokenizer = None
        self.processor: Optional[Any] = None
        self.trajectory_mask_builder: Optional[TrajectoryMaskBuilder] = None
        self.chat_template_adapter = None  # type: ignore[type-arg]
        self.remote_engine_url: Optional[str] = None  # Base URL without /v1
        self._http_client: Optional[httpx.AsyncClient] = None
        self._builder_executor: Optional[ThreadPoolExecutor] = None
        self.max_length: Optional[int] = None
        self.max_response_length: Optional[int] = None
        # Sampling params
        self.temperature: float = 1.0
        self.top_p: float = 1.0

    def get_http_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client with connection pooling."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_connections=2048,
                    max_keepalive_connections=512
                ),
                timeout=httpx.Timeout(
                    connect=300.0,
                    read=None,
                    write=None,
                    pool=None,
                ),
            )
        return self._http_client

    def get_builder_executor(self) -> ThreadPoolExecutor:
        """Get or create the dedicated builder executor."""
        if self._builder_executor is None:
            self._builder_executor = ThreadPoolExecutor(
                max_workers=_PROXY_WORKERS,
                thread_name_prefix="llm-proxy",
            )
            logger.info(
                "Initialized llm_proxy executor: workers=%d",
                _PROXY_WORKERS,
            )
        return self._builder_executor

    async def close(self):
        """Close the HTTP client."""
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None
        if self._builder_executor is not None:
            self._builder_executor.shutdown(wait=False, cancel_futures=True)
            self._builder_executor = None


STATE = ProxyState()


def _stream_response(response: dict, message_obj: dict, finish_reason: str) -> StreamingResponse:
    """Convert a non-streaming chat completion response to SSE stream.

    The Safactory gateway expects standard OpenAI SSE chunks when the client
    sends stream=True.  The llm_proxy always calls SGLang /generate with
    stream=False (to get the full response at once for trajectory recording),
    then converts the result to SSE here so the gateway can properly parse
    and store the assistant message in its trajectory DB.

    Without this, the gateway receives a raw JSON blob as a single "chunk",
    _collect_stream_metadata cannot extract the assistant message, and the
    stored response is empty — leading to response_length=0 and reward=0.
    """
    chunk_id = response["id"]
    created = response["created"]
    model = response.get("model", "proxy")

    def _generate():
        # First chunk: role + full content
        first_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": message_obj.get("content", ""),
                },
                "finish_reason": None,
            }],
        }
        if message_obj.get("tool_calls"):
            first_chunk["choices"][0]["delta"]["tool_calls"] = message_obj["tool_calls"]
        yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

        # Final chunk: finish_reason
        final_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason,
            }],
        }
        # Carry the upstream weight_version through the SSE stream so the
        # gateway can persist it in telemetry metadata; without this the RL
        # buffer's weight_version filter rejects every group (stuck at 0)
        # once current_version rolls past off_by_n.
        metadata = response.get("metadata")
        if isinstance(metadata, dict) and metadata.get("weight_version") is not None:
            final_chunk["metadata"] = metadata
        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"

        # Done
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/chat/completions")
async def proxy_chat_completions(request: Request):
    """
    Proxy chat completions to the remote engine via /generate API.
    Records the trajectory (tokens, mask, logprobs) for training.

    The Safactory gateway always fronts this proxy and passes the session id
    via the X-Safactory-Session-Id header; that id keys the training trajectory.
    """
    session_id = request.headers.get("x-safactory-session-id")
    if not session_id:
        raise HTTPException(
            status_code=400,
            detail="missing X-Safactory-Session-Id header (gateway must front the llm_proxy)",
        )
    if STATE.remote_engine_url is None or STATE.tokenizer is None:
        raise HTTPException(status_code=503, detail="Proxy not initialized.")

    try:
        payload = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {e}")

    messages = payload.get("messages", [])
    # OpenHands sends OpenAI-style `tools` so the model sees the real tool
    # definitions (terminal/file_editor/...). Without passing them through,
    # the chat template never renders the <tools> system block and the model
    # hallucinates tool names (e.g. `bash` instead of `terminal`), so OpenHands
    # rejects every call ("Tool 'Bash' not found") and the agent never produces
    # a patch. Forward them to the mask builder so the prompt (and thus the
    # recorded trajectory) includes the tools system block.
    tools = payload.get("tools")
    # Normalize messages via the chat template adapter (e.g. Qwen needs
    # tool_calls.arguments as dict and content as string).
    messages = STATE.chat_template_adapter.normalize_messages(messages)

    # Get sampling params from payload or use defaults
    temperature = payload.get("temperature", STATE.temperature)
    top_p = payload.get("top_p", STATE.top_p)
    max_tokens = payload.get("max_tokens")
    is_stream = bool(payload.get("stream", False))
    remaining_tool_steps = request.headers.get("x-safactory-tool-steps-remaining")
    if remaining_tool_steps is not None:
        try:
            remaining_tool_steps = int(remaining_tool_steps)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid tool step budget") from exc

    # Prepare input tokens (with multimodal state like cumulative image_data).
    # Run in thread pool to avoid blocking the event loop (CPU-bound tokenization)
    loop = asyncio.get_running_loop()
    builder_executor = STATE.get_builder_executor()
    prep: PreparedPrompt = await loop.run_in_executor(
        builder_executor,
        STATE.trajectory_mask_builder.prepare_generate_input,
        session_id,
        messages,
        tools,
    )
    input_ids = prep.input_ids
    image_data = prep.image_data

    max_new_tokens = resolve_max_new_tokens(
        max_tokens,
        input_length=len(input_ids),
        max_length=STATE.max_length,
        max_response_length=STATE.max_response_length,
    )
    if max_new_tokens <= 0:
        logger.warning(f"Token budget exhausted: input_ids={len(input_ids)}, max_length={STATE.max_length}")
        # Build empty response
        _empty_msg = {"role": "assistant", "content": ""}
        _empty_response = {
            "id": f"chatcmpl-{session_id}-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "proxy",
            "choices": [{
                "index": 0,
                "message": _empty_msg,
                "finish_reason": "length"
            }],
            "usage": {
                "prompt_tokens": len(input_ids),
                "completion_tokens": 0,
                "total_tokens": len(input_ids)
            }
        }
        if is_stream:
            return _stream_response(_empty_response, _empty_msg, "length")
        return _empty_response

    # Build /generate request
    generate_payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
        },
        "return_logprob": True,
        "stream": False,
    }
    if image_data:
        generate_payload["image_data"] = image_data

    # Call /generate endpoint
    http_client = STATE.get_http_client()
    url = f"{STATE.remote_engine_url}/generate"

    # Session affinity: when the SGLang router runs the `consistent_hashing`
    # policy, it pins all turns of a session (keyed by this header) to one
    # worker so the worker's RadixAttention prefix tree keeps reusing the
    # session's growing history. Without it the default cache_aware policy
    # scatters turns across workers and ~78% of prefills recompute the full
    # prompt from scratch. Harmless when the router uses a non-hashing policy
    # (unknown header is ignored).
    gen_headers: dict[str, str] = {"Content-Type": "application/json"}
    if session_id:
        gen_headers["X-SMG-Routing-Key"] = session_id

    try:
        logger.debug(f"Calling /generate: input_ids length={len(input_ids)}, max_new_tokens={max_new_tokens}")
        resp = await http_client.post(
            url,
            json=generate_payload,
            headers=gen_headers
        )
        resp.raise_for_status()
        resp_json = resp.json()
        logger.debug(f"Generate response: text length={len(resp_json.get('text', ''))}")
    except Exception as e:
        import traceback
        logger.error(f"Generate failed: {traceback.format_exc()}")
        raise HTTPException(status_code=502, detail=f"Failed to call /generate: {traceback.format_exc()}")

    # Extract response data
    output_ids = resp_json.get("output_ids", [])
    output_logprobs = resp_json.get("meta_info", {}).get("output_token_logprobs", [])
    finish_reason_info = resp_json.get("meta_info", {}).get("finish_reason", {})

    # Determine finish_reason
    if isinstance(finish_reason_info, dict):
        finish_reason = finish_reason_info.get("type", "stop")
    else:
        finish_reason = "stop"

    # Get assistant_text from generate API response (already decoded)
    assistant_text = resp_json.get("text", "")

    # Convert model text-format tool calls into OpenAI `tool_calls` so
    # OpenHands executes them (e.g. Qwen emits <function=...> as text).
    msg_content, tool_calls, tool_finish = STATE.chat_template_adapter.parse_tool_calls(
        assistant_text, tools
    )
    tool_calls = limit_tool_calls(tool_calls, remaining_tool_steps)
    if tool_calls:
        message_obj = {"role": "assistant", "content": msg_content, "tool_calls": tool_calls}
        resp_finish_reason = tool_finish
    else:
        message_obj = {"role": "assistant", "content": assistant_text}
        resp_finish_reason = finish_reason

    # Save trajectory. Pass a NORMALIZED copy of message_obj so the trie
    # stores the same message format as the DB after normalization. The raw
    # assistant_text is still used for token/mask computation. We normalize a
    # COPY so the response sent to OpenHands keeps the original format.
    if STATE.trajectory_mask_builder is not None:
        try:
            trie_msg = STATE.chat_template_adapter.normalize_messages(
                [copy.deepcopy(message_obj)]
            )[0]
            await loop.run_in_executor(
                builder_executor,
                STATE.trajectory_mask_builder.record_generation,
                prep,
                output_ids,
                output_logprobs,
                assistant_text,
                finish_reason,
                trie_msg,
            )
        except Exception as e:
            import traceback
            logger.warning(f"Failed to save trajectory: {traceback.format_exc()}")

    # Build OpenAI-compatible response
    response = {
        "id": f"chatcmpl-{session_id}-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "proxy",
        "choices": [{
            "index": 0,
            "message": message_obj,
            "finish_reason": resp_finish_reason
        }],
        "usage": {
            "prompt_tokens": len(input_ids),
            "completion_tokens": len(output_ids),
            "total_tokens": len(input_ids) + len(output_ids)
        },
        "metadata": {
            "weight_version": resp_json.get("meta_info", {}).get("weight_version")
        }
    }

    if is_stream:
        return _stream_response(response, message_obj, resp_finish_reason)
    return response


@app.post("/v1/responses")
async def proxy_responses(request: Request):
    """Serve Codex's Responses API using the same token-capturing pipeline."""
    session_id = request.headers.get("x-safactory-session-id")
    if not session_id:
        raise HTTPException(
            status_code=400,
            detail="missing X-Safactory-Session-Id header (gateway must front the llm_proxy)",
        )
    if STATE.remote_engine_url is None or STATE.tokenizer is None:
        raise HTTPException(status_code=503, detail="Proxy not initialized.")

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
    if payload.get("previous_response_id") or payload.get("store") is True:
        raise HTTPException(
            status_code=400,
            detail="Send full input history with store=false; stored responses are unsupported",
        )

    try:
        messages = translate_responses_input(
            payload.get("input", []), payload.get("instructions")
        )
        tools = translate_responses_tools(payload.get("tools"))
    except ResponsesProtocolError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    messages = STATE.chat_template_adapter.normalize_messages(messages)

    temperature = payload.get("temperature", STATE.temperature)
    top_p = payload.get("top_p", STATE.top_p)
    max_tokens = payload.get("max_output_tokens")
    is_stream = bool(payload.get("stream", False))
    model = str(payload.get("model") or "proxy")

    loop = asyncio.get_running_loop()
    builder_executor = STATE.get_builder_executor()
    prep: PreparedPrompt = await loop.run_in_executor(
        builder_executor,
        STATE.trajectory_mask_builder.prepare_generate_input,
        session_id,
        messages,
        tools,
    )
    input_ids = prep.input_ids
    image_data = prep.image_data

    max_new_tokens = resolve_max_new_tokens(
        max_tokens,
        input_length=len(input_ids),
        max_length=STATE.max_length,
        max_response_length=STATE.max_response_length,
    )

    if max_new_tokens <= 0:
        response = build_responses_response(
            model=model,
            output=responses_output_items("", None, payload.get("tools")),
            input_tokens=len(input_ids),
            output_tokens=0,
            finish_reason="length",
        )
        if is_stream:
            return StreamingResponse(
                response_sse_events(response), media_type="text/event-stream"
            )
        return response

    generate_payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
        },
        "return_logprob": True,
        "stream": False,
    }
    if image_data:
        generate_payload["image_data"] = image_data

    try:
        resp = await STATE.get_http_client().post(
            f"{STATE.remote_engine_url}/generate",
            json=generate_payload,
            headers={
                "Content-Type": "application/json",
                "X-SMG-Routing-Key": session_id,
            },
        )
        resp.raise_for_status()
        resp_json = resp.json()
    except Exception as exc:
        import traceback

        logger.error("Responses /generate failed: %s", traceback.format_exc())
        raise HTTPException(
            status_code=502, detail=f"Failed to call /generate: {exc}"
        ) from exc

    output_ids = resp_json.get("output_ids", [])
    output_logprobs = resp_json.get("meta_info", {}).get(
        "output_token_logprobs", []
    )
    finish_reason_info = resp_json.get("meta_info", {}).get("finish_reason", {})
    finish_reason = (
        finish_reason_info.get("type", "stop")
        if isinstance(finish_reason_info, dict)
        else "stop"
    )
    assistant_text = resp_json.get("text", "")
    content, tool_calls, _tool_finish = STATE.chat_template_adapter.parse_tool_calls(
        assistant_text, tools
    )
    manager_msg = responses_manager_message(content, tool_calls)

    if STATE.trajectory_mask_builder is not None:
        try:
            trie_msg = STATE.chat_template_adapter.normalize_messages(
                [copy.deepcopy(manager_msg)]
            )[0]
            await loop.run_in_executor(
                builder_executor,
                STATE.trajectory_mask_builder.record_generation,
                prep,
                output_ids,
                output_logprobs,
                assistant_text,
                finish_reason,
                trie_msg,
            )
        except Exception:
            import traceback

            logger.warning(
                "Failed to save Responses trajectory: %s", traceback.format_exc()
            )

    output = responses_output_items(content, tool_calls, payload.get("tools"))
    response = build_responses_response(
        model=model,
        output=output,
        input_tokens=len(input_ids),
        output_tokens=len(output_ids),
        finish_reason=finish_reason,
        weight_version=resp_json.get("meta_info", {}).get("weight_version"),
    )
    if is_stream:
        return StreamingResponse(
            response_sse_events(response),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return response


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "initialized": STATE.tokenizer is not None,
        "remote_engine_url": STATE.remote_engine_url,
    }


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    await STATE.close()
