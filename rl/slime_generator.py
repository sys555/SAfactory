import atexit
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional
import copy

# Add rl directory to path for utils import
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

_MASK_DIR = os.path.join(_SCRIPT_DIR, "mask")
if _MASK_DIR not in sys.path:
    sys.path.insert(0, _MASK_DIR)

from utils import get_env, AggType, MetricsRecorder

import aiohttp
import requests
import uvicorn
from transformers import AutoTokenizer
from transformers import AutoProcessor, PreTrainedTokenizerBase, ProcessorMixin

from slime.utils.async_utils import run
from slime.utils.types import Sample
try:
    from slime.rollout.base_types import RolloutFnEvalOutput
except ImportError:  # Slime v0.4 accepts the same payload as a legacy dict.
    RolloutFnEvalOutput = None

import llm_proxy as _llm_proxy_module
from trajectory_mask_builder import TrajectoryMaskBuilder
from chat_template_adapter import create_adapter
from opd.teacher_log_probs import attach_teacher_log_probs

from timing_log import emit as _timing_emit, now_s as _timing_now
from rollout_ids import group_ids_from_metadata
from swe_smith_eval import (
    prepare_fixed_patcheval_config,
    prepare_fixed_validation_config,
)
from rollout_lifecycle import (
    RolloutProducerWatchdog,
    colocate_enabled,
    restart_launcher_each_step,
)

__all__ = ["generate_rollout"]

logger = logging.getLogger(__name__)

# Timestamp (perf_counter) at the end of the previous rollout step, used to
# derive the inter-step "train time" (time slime spends on the GRPO update +
# checkpointing between two rollout calls). None before the first step.
_prev_rollout_end: Optional[float] = None

# Wall-clock epoch seconds (time.time()) of the previous rollout_step emission.
# The weight update of step N completes during the train phase right after the
# rollout_step N event, so the interval between two consecutive weight updates
# equals the gap between two consecutive rollout_step emissions. We record
# that gap as `weight_update_interval_s` so the real update-weight cadence is
# directly readable from the log without post-processing timestamps.
_prev_rollout_step_ts: Optional[float] = None

# Global variables
TOKENIZER = None
TRAJECTORY_MASK_BUILDER = None
START_ROLLOUT = True
_LLM_PROXY_STARTED = False
_TRAININFO_EXECUTOR: Optional[ThreadPoolExecutor] = None

_llm_proxy_port = int(get_env("LLM_PROXY_PORT"))


def _stop_rollout_http_timeout_s() -> float:
    configured = os.environ.get("AIEVOBOX_STOP_ROLLOUT_HTTP_TIMEOUT_S")
    if configured:
        try:
            return max(1.0, float(configured))
        except ValueError:
            logger.warning(
                "Invalid AIEVOBOX_STOP_ROLLOUT_HTTP_TIMEOUT_S=%r; "
                "deriving timeout from launcher grace period",
                configured,
            )
    try:
        launcher_timeout = float(
            os.environ.get("AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S", "120") or 120
        )
    except ValueError:
        launcher_timeout = 120.0
    return max(15.0, launcher_timeout + 15.0)


def _positive_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return float(default)
    try:
        return max(1.0, float(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using %.1f", name, raw, default)
        return float(default)


def _nonnegative_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return int(default)
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", name, raw, default)
        return int(default)


def _stop_rollout_strict(base_url: str, *, reason: str) -> dict:
    """Stop a producer and reject a non-graceful or ambiguous drain."""
    response = requests.post(
        f"{base_url}/stop_rollout", timeout=_stop_rollout_http_timeout_s()
    )
    response.raise_for_status()
    payload = response.json() if response.content else {}
    if payload.get("graceful") is False:
        raise RuntimeError(f"{reason}: rollout producer required force kill: {payload}")
    return payload


def _rollout_producer_health(api_base_url: str) -> tuple[bool, str | None]:
    response = requests.get(f"{api_base_url}/health", timeout=10)
    response.raise_for_status()
    payload = response.json()
    return (
        bool(payload.get("aievobox_running")),
        str(payload.get("activity_marker") or "").strip() or None,
    )


async def _restart_rollout_producer(
    api_base_url: str,
    args,
    data_buffer,
    *,
    reason: str,
    rollout_id: int,
) -> None:
    if reason != "producer_exit":
        try:
            response = await asyncio.to_thread(
                requests.post,
                f"{api_base_url}/stop_rollout",
                timeout=_stop_rollout_http_timeout_s(),
            )
            response.raise_for_status()
        except Exception:
            logger.warning(
                "Failed to stop stalled rollout producer before restart",
                exc_info=True,
            )

    metadata = data_buffer.get_metadata()
    await asyncio.to_thread(
        start_rollout, api_base_url, args, metadata, rollout_id
    )
    logger.warning("Rollout producer restarted: reason=%s", reason)


def _resolve_traininfo_workers() -> int:
    default_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
    raw = os.getenv("AIEVOBOX_TRAININFO_WORKERS")
    if not raw:
        return default_workers
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning(
            "Invalid AIEVOBOX_TRAININFO_WORKERS=%r, fallback to default=%d",
            raw,
            default_workers,
        )
        return default_workers


_TRAININFO_WORKERS = _resolve_traininfo_workers()


def _get_traininfo_executor() -> ThreadPoolExecutor:
    global _TRAININFO_EXECUTOR

    if _TRAININFO_EXECUTOR is None:
        _TRAININFO_EXECUTOR = ThreadPoolExecutor(
            max_workers=_TRAININFO_WORKERS,
            thread_name_prefix="traininfo",
        )
        logger.info(
            "Initialized traininfo executor: workers=%d",
            _TRAININFO_WORKERS,
        )
    return _TRAININFO_EXECUTOR


def _shutdown_traininfo_executor() -> None:
    global _TRAININFO_EXECUTOR

    if _TRAININFO_EXECUTOR is not None:
        _TRAININFO_EXECUTOR.shutdown(wait=False, cancel_futures=True)
        _TRAININFO_EXECUTOR = None


atexit.register(_shutdown_traininfo_executor)


def decode_tokens_with_mask_debug(tokenizer, token_ids, loss_mask):
    """
    token_ids: 全部 tokens
    loss_mask: 从第一个 1 开始的 mask（已去掉尾部 0）

    返回 [(text, 0/1), ...] 合并连续相同 mask 的段
    """
    if not token_ids:
        return []

    # 前面没有 mask 覆盖的部分，mask 都是 0
    prefix_len = len(token_ids) - len(loss_mask)
    full_mask = [0] * prefix_len + loss_mask

    # 合并连续相同 mask 的段
    segments = []
    current_tokens = [token_ids[0]]
    current_mask = full_mask[0]

    for tid, mask in zip(token_ids[1:], full_mask[1:]):
        if mask == current_mask:
            current_tokens.append(tid)
        else:
            segments.append((tokenizer.decode(current_tokens), current_mask))
            current_tokens = [tid]
            current_mask = mask

    if current_tokens:
        segments.append((tokenizer.decode(current_tokens), current_mask))

    return segments


def write_debug_to_file(
    tokenizer,
    rollout_id: int,
    record: Dict,
    oai_messages: List[Dict],
    token_ids: List[int],
    loss_mask: List[int],
    response_length: int,
):
    """将训练数据的调试信息写入文件。"""
    debug_dir = os.path.join(get_env("AIEVOBOX_ROOT"), "logs")
    os.makedirs(debug_dir, exist_ok=True)

    debug_segments = decode_tokens_with_mask_debug(tokenizer, token_ids, loss_mask)

    # 解析 messages 中的 JSON content
    oai_messages_parsed = copy.deepcopy(oai_messages)
    for msg in oai_messages_parsed:
        if isinstance(msg.get("content"), str):
            try:
                msg["content"] = json.loads(msg["content"])
            except json.JSONDecodeError:
                pass

    debug_file = os.path.join(debug_dir, f"train_{rollout_id}.log")
    with open(debug_file, "a+", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "messages": oai_messages_parsed,
                    "debug_segments": debug_segments,
                    "index": record["instance_id"],
                    "prompt": record["uid"],
                    "tokens": token_ids,
                    "response_length": response_length,
                    "reward": record["reward"],
                    "status": (
                        "completed"
                        if "finish_reason" not in record["extra_info"]
                        or record["extra_info"]["finish_reason"] != "length"
                        else "truncated"
                    ),
                    "loss_mask": loss_mask,
                    "metadata": record["extra_info"],
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def _init_llm_proxy_server(args):
    """Initialize tokenizer, processor, TrajectoryMaskBuilder, and start the
    llm_proxy HTTP server in a background daemon thread.

    This is called once (idempotent).  The HTTP server is needed so that
    AIEvoBox environments can hit ``/v1/{session_id}/chat/completions``.
    Training data is read directly from TRAJECTORY_MASK_BUILDER in memory.
    """
    global TOKENIZER, TRAJECTORY_MASK_BUILDER, _LLM_PROXY_STARTED

    if _LLM_PROXY_STARTED:
        return

    # 1. Tokenizer
    if TOKENIZER is None:
        TOKENIZER = AutoTokenizer.from_pretrained(
            args.hf_checkpoint, trust_remote_code=True
        )

    # 2. Processor (optional, VLM only)
    processor = None
    try:
        proc = AutoProcessor.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
        if isinstance(proc, PreTrainedTokenizerBase) or not isinstance(
            proc, ProcessorMixin
        ):
            proc = None
        processor = proc
    except Exception:
        processor = None

    # 3. Chat template adapter (model-specific normalization / tool-call parsing)
    adapter_type = os.environ.get("LOSS_MASK_TYPE", "")
    _chat_adapter = create_adapter(adapter_type, TOKENIZER, processor)

    # 4. TrajectoryMaskBuilder (uses the adapter for message rendering)
    TRAJECTORY_MASK_BUILDER = TrajectoryMaskBuilder(
        TOKENIZER, processor, adapter=_chat_adapter
    )

    # 5. Wire into llm_proxy module STATE (shared in-process)
    state = _llm_proxy_module.STATE
    state.tokenizer = TOKENIZER
    state.processor = processor
    state.trajectory_mask_builder = TRAJECTORY_MASK_BUILDER
    state.chat_template_adapter = _chat_adapter

    remote_engine_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    state.remote_engine_url = remote_engine_url
    max_length_str = os.environ.get("LLM_MAX_LENGTH")
    state.max_length = int(max_length_str) if max_length_str else None
    state.max_response_length = int(args.rollout_max_response_len)
    state.temperature = float(os.environ.get("LLM_TEMPERATURE", "1.0"))
    state.top_p = float(os.environ.get("LLM_TOP_P", "1.0"))

    # 5. Start uvicorn in a daemon thread
    def _run_server():
        uvicorn.run(
            _llm_proxy_module.app,
            host="0.0.0.0",
            port=_llm_proxy_port,
            timeout_keep_alive=5,
            log_level="warning",
        )

    server_thread = threading.Thread(target=_run_server, daemon=True)
    server_thread.start()

    # 6. Wait until the server is ready
    for _ in range(30):
        try:
            r = requests.get(f"http://127.0.0.1:{_llm_proxy_port}/health", timeout=2)
            if r.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("LLM proxy HTTP server failed to start within 30 s")

    logger.info(f"LLM proxy server started in-process on port {_llm_proxy_port}")
    _LLM_PROXY_STARTED = True


def build_loss_mask_from_response_mask(
    tokens: List[int],
    response_mask: List[int],
) -> tuple[List[int], List[int], int]:
    """Convert full-length token-level response_mask to (token_ids, loss_mask, response_length).

    Returns:
        - token_ids: 完整的 tokens（未截取）
        - loss_mask: 从第一个 mask=1 的位置开始截取到末尾
        - response_length: loss_mask 的长度

    注意：token_ids 和 loss_mask 的长度不同，loss_mask 对应 token_ids 的后半部分。
    """
    # 边界情况：空输入
    if not tokens or not response_mask:
        return list(tokens or []), [], 0

    # 验证长度一致性
    if len(tokens) != len(response_mask):
        raise ValueError(
            f"Tokens and response_mask have different lengths: {len(tokens)} != {len(response_mask)}"
        )

    # 找到第一个生成 token 的位置（mask=1）
    try:
        first_generated_idx = response_mask.index(1)
    except ValueError:
        # 没有生成内容（全是 mask=0）
        return list(tokens), [], 0

    # 从第一个生成 token 开始截取 loss_mask
    loss_mask = response_mask[first_generated_idx:]
    response_length = len(loss_mask)

    return tokens, loss_mask, response_length


def _get_record_training_info(record: Dict[str, Any]) -> Dict[str, Any]:
    oai_messages = record["messages"]
    session_id = record["extra_info"].get("session_id", "")
    # Re-apply the SAME normalization llm_proxy applied at generation time
    # (e.g. Qwen: tool_call.arguments JSON string -> dict; content None -> "").
    # The mask builder's in-memory session tree stores NORMALIZED messages
    # (prepare_generate_input is called after adapter.normalize_messages
    # in llm_proxy.proxy_chat_completions). The DB, however, stores the raw
    # OpenAI format (arguments as JSON string, content possibly null). Without
    # re-normalizing here, _message_matches compares dict-arguments vs
    # JSON-string-arguments (and "" vs None content) -> matched=0 for every
    # session -> 0 trainable groups -> no training -> weight_version stuck at 1.
    oai_messages = _llm_proxy_module.STATE.chat_template_adapter.normalize_messages(
        oai_messages
    )
    tokens, response_mask, _image_data, messages_str, mm_train_inputs = (
        TRAJECTORY_MASK_BUILDER.get_training_info(
            session_id,
            oai_messages,
        )
    )
    return {
        "tokens": tokens,
        "response_mask": response_mask,
        "messages_str": messages_str,
        "mm_train_inputs": mm_train_inputs,
    }


def group_by_instance_id(results: List[Dict]) -> List[List[Dict]]:
    """按 instance_id 将样本分组。

    Args:
        results: 样本列表，每个样本必须包含 instance_id

    Returns:
        分组后的样本列表 List[List[Dict]]
    """
    if not results:
        return []

    groups = {}
    for item in results:
        instance_id = item.get("instance_id")
        if instance_id is None:
            raise ValueError("instance_id must be in item")
        if instance_id not in groups:
            groups[instance_id] = []
        groups[instance_id].append(item)

    return list(groups.values())


async def get_rollout_data(
    api_base_url: str,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    poll_timeout_s = _positive_float_env("AIEVOBOX_ROLLOUT_POLL_TIMEOUT_S", 30.0)
    deadline = time.monotonic() + poll_timeout_s
    async with aiohttp.ClientSession() as session:
        while True:
            async with session.post(
                f"{api_base_url}/get_rollout_data",
                json={},
                timeout=aiohttp.ClientTimeout(total=min(30.0, poll_timeout_s)),
            ) as response:
                response.raise_for_status()
                resp_json = await response.json()
                if resp_json["success"]:
                    break
            if time.monotonic() >= deadline:
                logger.info(
                    "Rollout data is not ready after %.1fs; returning to watchdog",
                    poll_timeout_s,
                )
                return [], {}
            await asyncio.sleep(min(3.0, max(0.0, deadline - time.monotonic())))

        data = resp_json["data"]
        meta_info = {}
        if isinstance(data, list):
            if "data" in data[0]:
                data = [item["data"] for item in data]
        elif isinstance(data, dict):
            if "data" in data:
                meta_info = data["meta_info"]
                data = data["data"]
        print(f"Meta info: {meta_info}")
        required_keys = {"uid", "instance_id", "messages", "reward", "extra_info"}
        for item in data:
            if not required_keys.issubset(item.keys()):
                raise ValueError(f"Missing required keys in response item: {item}")

        return data, meta_info


def _eval_config(name: str, fallback: str = "") -> str:
    """Resolve an evaluation-only setting without changing training settings."""
    return str(
        os.environ.get(name)
        or (os.environ.get("CODING_PPO_VALIDATION_CONFIG") if name == "PPO_VALIDATION_CONFIG" else "")
        or fallback
        or ""
    ).strip()


async def _generate_validation_rollout(args, rollout_id: int) -> Any:
    """Run a blocking, isolated validation pass for the configured benchmark.

    The training producer is drained first.  Validation uses a separate
    producer database/job session and a separate buffer progress file, so its
    rows and skip metadata can never enter the PPO buffer.  The next training
    call starts the normal producer again.
    """
    global START_ROLLOUT

    base_url = args.rollout_buffer_url
    proxy_state = _llm_proxy_module.STATE
    previous_sampling = (
        proxy_state.temperature,
        proxy_state.top_p,
        proxy_state.max_response_length,
    )
    _stop_rollout_strict(base_url, reason="before validation")
    # The next normal training call must create a fresh producer even if
    # validation startup fails part-way through.
    START_ROLLOUT = True

    validation_config = _eval_config("PPO_VALIDATION_CONFIG")
    if not validation_config:
        raise RuntimeError(
            "Synchronous evaluation requires PPO_VALIDATION_CONFIG or "
            "CODING_PPO_VALIDATION_CONFIG"
        )
    eval_count = _nonnegative_int_env("SAFACTORY_EVAL_NUM_TASKS", 222)
    if eval_count <= 0:
        raise ValueError("SAFACTORY_EVAL_NUM_TASKS must be positive")
    run_dir = os.environ.get("AIEVOBOX_RUN_DIR") or os.path.dirname(
        os.environ.get("SAFACTORY_TIMING_LOG") or "/tmp"
    )
    eval_db_root = os.environ.get("AIEVOBOX_EVAL_DB_ROOT") or os.path.join(
        run_dir, "eval-db"
    )
    os.makedirs(eval_db_root, exist_ok=True)
    eval_kind = str(os.environ.get("SAFACTORY_EVAL_KIND") or "swe_smith").strip().lower()
    if eval_kind in {"patcheval", "patch_eval"}:
        validation_config, validation_manifest = prepare_fixed_patcheval_config(
            validation_config, eval_db_root, eval_count
        )
    else:
        validation_config, validation_manifest = prepare_fixed_validation_config(
            validation_config,
            eval_db_root,
            eval_count,
            dataset_override=os.environ.get("SAFACTORY_EVAL_DATASET"),
            exclude_dataset=os.environ.get("SAFACTORY_EVAL_EXCLUDE_DATASET"),
        )
    validation_start = _eval_config("AIEVOBOX_EVAL_AGENT_START_CONFIG")
    if not validation_start:
        validation_start = str(os.environ.get("AIEVOBOX_AGENT_START_CONFIG") or "").strip()
    eval_pool = _nonnegative_int_env("AIEVOBOX_EVAL_POOL_SIZE", eval_count)
    invocation_id = f"rollout-{rollout_id}-{uuid.uuid4().hex}"
    invocation_dir = os.path.join(eval_db_root, invocation_id)
    os.makedirs(invocation_dir, exist_ok=False)
    eval_db = os.path.join(invocation_dir, "validation.db")
    payload = {
        "evaluation": True,
        "agent_config": validation_config,
        "agent_start_config": validation_start or None,
        "db_url": f"sqlite:///{eval_db}",
        "job_session": f"validation-{invocation_id}",
        "group_size": 1,
        "batch_size": eval_count,
        "pool_size": eval_pool,
        "max_steps": int(os.environ.get("AIEVOBOX_EVAL_MAX_STEPS") or 1),
        "num_process": str(eval_pool),
        "num_epoch": "1",
        "remote_engine_url": f"http://{args.sglang_router_ip}:{args.sglang_router_port}",
        "remote_buffer_url": base_url,
        "task_type": args.rollout_task_type,
        "num_repeat_per_sample": 1,
        "max_tokens": int(getattr(args, "eval_max_response_len", None) or args.rollout_max_response_len),
        "sampling_params": {
            "max_tokens": int(getattr(args, "eval_max_response_len", None) or args.rollout_max_response_len),
            "temperature": (
                args.eval_temperature
                if getattr(args, "eval_temperature", None) is not None
                else args.rollout_temperature
            ),
            "top_p": (
                args.eval_top_p
                if getattr(args, "eval_top_p", None) is not None
                else args.rollout_top_p
            ),
        },
        "tokenizer_path": args.hf_checkpoint,
        "restart_training": False,
    }
    if validation_start:
        payload["agent_start_config"] = validation_start

    proxy_state.temperature = (
        args.eval_temperature
        if getattr(args, "eval_temperature", None) is not None
        else args.rollout_temperature
    )
    proxy_state.top_p = (
        args.eval_top_p
        if getattr(args, "eval_top_p", None) is not None
        else args.rollout_top_p
    )
    proxy_state.max_response_length = int(
        getattr(args, "eval_max_response_len", None) or args.rollout_max_response_len
    )
    started = _timing_now()
    records: list[dict[str, Any]] = []
    try:
        control_timeout_s = _positive_float_env(
            "AIEVOBOX_ROLLOUT_CONTROL_TIMEOUT_S", 120.0
        )
        response = await asyncio.to_thread(
            requests.post,
            f"{base_url}/start_rollout",
            json=payload,
            timeout=control_timeout_s + 15.0,
        )
        response.raise_for_status()
        hard_timeout = _positive_float_env("SAFACTORY_EVAL_TIMEOUT_S", 4200.0)
        deadline = time.monotonic() + hard_timeout
        while time.monotonic() < deadline:
            batch, meta = await get_rollout_data(base_url)
            if not batch:
                await asyncio.sleep(3)
                continue
            records.extend(batch)
            batch_id = meta.get("batch_id") if isinstance(meta, dict) else None
            if batch_id:
                response = await asyncio.to_thread(
                    requests.post,
                    f"{base_url}/ack_rollout_data",
                    json={"batch_id": batch_id},
                    timeout=30,
                )
                response.raise_for_status()
            break
        else:
            raise TimeoutError(f"validation did not produce {eval_count} tasks within {hard_timeout:.0f}s")
    finally:
        try:
            await asyncio.to_thread(
                _stop_rollout_strict, base_url, reason="after validation"
            )
        finally:
            (
                proxy_state.temperature,
                proxy_state.top_p,
                proxy_state.max_response_length,
            ) = previous_sampling
            START_ROLLOUT = True

    rewards = [float(row.get("reward", 0.0)) for row in records]
    truncated = [bool((row.get("extra_info") or {}).get("truncated")) for row in records]
    if len(records) != eval_count or len({row.get("instance_id") for row in records}) != eval_count:
        raise RuntimeError(
            f"validation returned an invalid fixed denominator: "
            f"records={len(records)} unique_tasks={len({row.get('instance_id') for row in records})} "
            f"expected={eval_count}"
        )
    with open(validation_manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    task_by_group = {task["group_id"]: task for task in manifest.get("tasks", [])}
    for row in records:
        extra = row.get("extra_info") or {}
        task = task_by_group.get(str(row.get("instance_id")), {})
        _timing_emit(
            "validation_task",
            rollout_id=rollout_id,
            task_id=task.get("task_id"),
            source_row_index=task.get("source_row_index"),
            group_id=row.get("instance_id"),
            reward=float(row.get("reward", 0.0)),
            truncated=bool(extra.get("truncated")),
            steps=extra.get("steps"),
            completed_at=extra.get("timestamp"),
        )
    eval_samples = []
    for index, (row, is_truncated) in enumerate(zip(records, truncated)):
        tokens: list[int] = []
        loss_mask: list[int] = []
        response_length = 0
        try:
            training_info = _get_record_training_info(row)
            tokens, loss_mask, response_length = build_loss_mask_from_response_mask(
                training_info["tokens"], training_info["response_mask"]
            )
        except Exception:
            logger.warning(
                "Could not reconstruct validation token metrics for group=%s",
                row.get("instance_id"),
                exc_info=True,
            )
        eval_samples.append(
            Sample(
                index=str(row.get("instance_id") or index),
                prompt=str(row.get("uid") or ""),
                tokens=tokens,
                loss_mask=loss_mask,
                reward=float(row.get("reward", 0.0)),
                response_length=response_length,
                status=(
                    Sample.Status.TRUNCATED
                    if is_truncated
                    else Sample.Status.COMPLETED
                ),
                metadata=dict(row.get("extra_info") or {}),
            )
        )
    elapsed = _timing_now() - started
    _timing_emit(
        "validation_rollout",
        rollout_id=rollout_id,
        evaluation=True,
        tasks=len(records),
        requested_tasks=eval_count,
        reward_mean=(sum(rewards) / len(rewards) if rewards else None),
        truncated_ratio=(sum(truncated) / len(truncated) if truncated else None),
        elapsed_s=round(elapsed, 3),
        validation_config=validation_config,
        validation_manifest=validation_manifest,
    )
    logger.info(
        "validation rollout=%s tasks=%s/%s reward_mean=%s elapsed_s=%.3f",
        rollout_id, len(records), eval_count,
        (sum(rewards) / len(rewards) if rewards else None), elapsed,
    )

    # Upload validation metrics to WandB
    try:
        import wandb
        if wandb.run is not None:
            eval_metrics = {
                "eval/reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
                "eval/tasks_completed": len(records),
                "eval/tasks_requested": eval_count,
                "eval/truncated_ratio": sum(truncated) / len(truncated) if truncated else 0.0,
                "eval/elapsed_s": elapsed,
                "rollout/step": rollout_id,
            }
            wandb.log(eval_metrics)
            logger.info("Validation metrics uploaded to WandB: %s", eval_metrics)
    except Exception as e:
        logger.warning("Failed to upload validation metrics to WandB: %s", e)

    result_key = (
        "patcheval_validation"
        if eval_kind in {"patcheval", "patch_eval"}
        else "swebench_verified_validation"
        if eval_kind == "swebench_verified"
        else "swe_smith_validation"
    )
    data = {
        result_key: {
            "rewards": rewards,
            "truncated": truncated,
            "samples": eval_samples,
        }
    }
    return RolloutFnEvalOutput(data=data) if RolloutFnEvalOutput is not None else data


def start_rollout(api_base_url: str, args, metadata, rollout_id: int):
    url = f"{api_base_url}/start_rollout"
    print(f"metadata: {metadata}")
    finished_groups_instance_id_list = group_ids_from_metadata(metadata)
    restart_training = (
        os.environ.get("SLIME_ROLLBUF_RESTART_TRAINING", "True").strip().lower()
        == "true"
    )
    # Some Slime releases accept --rollout-num-process in the launcher but do
    # not retain it on the rollout-function args object.  The environment is
    # the canonical campaign setting and prevents silently falling back to
    # Slime's legacy default of 100 workers.
    configured_num_process = str(
        os.environ.get("ROLLOUT_NUM_PROCESS")
        or getattr(args, "rollout_num_process", 100)
    ).strip()
    try:
        if int(configured_num_process) <= 0:
            raise ValueError
    except ValueError as exc:
        raise RuntimeError(
            f"ROLLOUT_NUM_PROCESS must be a positive integer: {configured_num_process!r}"
        ) from exc
    payload = {
        "rollout_id": int(rollout_id),
        "num_process": configured_num_process,
        "num_epoch": str(args.num_epoch or 3),
        "remote_engine_url": f"http://{args.sglang_router_ip}:{args.sglang_router_port}",
        "remote_buffer_url": args.rollout_buffer_url,
        "task_type": args.rollout_task_type,
        "num_repeat_per_sample": int(args.n_samples_per_prompt),
        "max_tokens": int(args.rollout_max_response_len),
        "sampling_params": {
            "max_tokens": int(args.rollout_max_response_len),
            "temperature": args.rollout_temperature,
            "top_p": args.rollout_top_p,
        },
        "tokenizer_path": args.hf_checkpoint,
        "skip_instance_ids": finished_groups_instance_id_list,
        "restart_training": restart_training,
    }
    print("start rollout with payload: ", payload)

    control_timeout_s = _positive_float_env(
        "AIEVOBOX_ROLLOUT_CONTROL_TIMEOUT_S", 120.0
    )
    deadline = time.monotonic() + control_timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            resp = requests.post(
                url, json=payload, timeout=control_timeout_s + 15.0
            )
            resp.raise_for_status()
            data = resp.json()
            print(f"[start_rollout] Success: {data}")
            return data
        except Exception as e:
            last_error = e
            print(f"[start_rollout] Failed to send rollout config: {e}")
            time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    raise RuntimeError(
        f"Failed to start rollout producer within {control_timeout_s:.0f}s: {last_error}"
    )


def filter_by_weight_version(data_buffer, current_version: int, off_by_n: int = 0):
    """根据权重版本过滤 buffer 中的数据。

    过滤掉那些权重版本与当前版本差距超过 off_by_n 的样本。

    Args:
        data_buffer: 数据 buffer
        current_version: 当前权重版本（当前 pipeline 中通常是 rollout_id + 1）
        off_by_n: 允许的最大权重差，默认为 0（只保留当前版本的数据）
    """
    buffer_length = data_buffer.get_buffer_length()
    if buffer_length == 0:
        return

    # 获取所有样本
    all_samples = data_buffer.get_samples(buffer_length)

    # 过滤样本
    filtered_samples = []
    for sample_group in all_samples:
        filtered_group = []
        len_sample_group = len(sample_group)
        for sample in sample_group:
            metadata = getattr(sample, "metadata", None) or {}
            sample_version = metadata.get("weight_version", 0)
            try:
                sample_version = int(sample_version)
            except (ValueError, TypeError):
                sample_version = 0

            # 检查权重版本差距是否在允许范围内
            if current_version - sample_version <= off_by_n:
                filtered_group.append(sample)
            else:
                logger.debug(
                    f"Filtered out sample with weight_version={sample_version}, "
                    f"current_version={current_version}, off_by_n={off_by_n}"
                )

        if filtered_group and len(filtered_group) == len_sample_group:
            filtered_samples.append(filtered_group)

    if filtered_samples:
        data_buffer.add_samples(filtered_samples)


async def generate_rollout_async(
    args, rollout_id: int, data_buffer, evaluation: bool = False
) -> Dict[str, Any]:
    if evaluation:
        # Evaluation has its own producer/DB path and never touches the PPO
        # DataBuffer.  Keep this branch explicit so training filters,
        # acknowledgements and skip IDs cannot leak across the boundary.
        return await _generate_validation_rollout(args, rollout_id)

    metrics = MetricsRecorder()
    collection_started = _timing_now()
    print("rollout_id: ", rollout_id)
    current_version = rollout_id + 1

    # 根据weight_version过滤已完成的数据
    off_by_n = int(get_env("RL_OFF_BY_N"))
    dapo_filter_enabled = os.environ.get("DAPO_filter", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    filter_by_weight_version(
        data_buffer, current_version=current_version, off_by_n=off_by_n
    )
    buffer_length = data_buffer.get_buffer_length()
    needed_groups = max(0, args.rollout_batch_size - buffer_length)
    data_number_to_fetch = needed_groups * args.n_samples_per_prompt
    print(
        f"INFO: buffer length: {buffer_length}, data_number_to_fetch: {data_number_to_fetch}"
    )
    if needed_groups <= 0:
        print(
            f"❕buffer length: {data_buffer.get_buffer_length()}, buffer has enough data, return {args.rollout_batch_size} prompts"
        )
        final_return_results = data_buffer.get_samples(args.rollout_batch_size)
        for group in final_return_results:
            for sample in group:
                if sample.reward is None:
                    raise RuntimeError(
                        "Encountered reward=None after rollout assembly. "
                        "The rollout buffer is likely underfilled."
                    )
                metrics.record("used/reward", float(sample.reward), AggType.MEAN)
                metrics.record(
                    "used/response_length", float(sample.response_length), AggType.MEAN
                )
                meta = getattr(sample, "metadata", {}) or {}
                metrics.record(
                    "used/weight_version",
                    float(meta.get("weight_version", 0)),
                    AggType.MEAN,
                )
        metrics.record(
            "used/count", float(sum(len(g) for g in final_return_results)), AggType.SUM
        )
        metrics.push(step=rollout_id)
        return final_return_results
    base_url = args.rollout_buffer_url
    tokenizer = TOKENIZER
    retry_times = 0
    finished_groups_instance_id_list = []
    watchdog_enabled = os.environ.get(
        "AIEVOBOX_ROLLOUT_WATCHDOG_ENABLED", "true"
    ).strip().lower() in {"1", "true", "yes", "on"}
    now = time.monotonic()
    watchdog = (
        RolloutProducerWatchdog(
            started_at=now,
            no_progress_timeout_s=_positive_float_env(
                "AIEVOBOX_ROLLOUT_NO_PROGRESS_TIMEOUT_S", 1800.0
            ),
            hard_timeout_s=_positive_float_env(
                "AIEVOBOX_ROLLOUT_HARD_TIMEOUT_S", 5400.0
            ),
            max_restarts=_nonnegative_int_env(
                "AIEVOBOX_ROLLOUT_MAX_PRODUCER_RESTARTS", 2
            ),
            progress_count=buffer_length,
        )
        if watchdog_enabled
        else None
    )
    health_interval_s = _positive_float_env(
        "AIEVOBOX_ROLLOUT_HEALTH_INTERVAL_S", 30.0
    )
    fetch_interval_s = _positive_float_env(
        "AIEVOBOX_ROLLOUT_FETCH_INTERVAL_S", 5.0
    )
    # /start_rollout returns after spawning a launcher thread, before the child
    # process is necessarily visible in /health. Give initial startup one poll
    # interval so the watchdog cannot race that handoff.
    next_health_check_at = now + health_interval_s
    if watchdog is None:
        logger.warning(
            "Rollout watchdog is disabled; waiting indefinitely for enough trainable groups"
        )

    if args.fetch_trajectory_retry_times == -1:
        print(
            f"⚠️  [get_rollout_data] Fetch trajectory retry times set to -1, will retry indefinitely until sufficient data is collected"
        )

    # 持续获取数据，直到 buffer 中有足够的可训练 groups
    while data_buffer.get_buffer_length() < args.rollout_batch_size and (
        args.fetch_trajectory_retry_times == -1
        or retry_times < args.fetch_trajectory_retry_times
    ):
        if watchdog is not None:
            now = time.monotonic()
            watchdog.observe(data_buffer.get_buffer_length(), now=now)
            producer_running = True
            if now >= next_health_check_at:
                try:
                    producer_running, activity_marker = await asyncio.to_thread(
                        _rollout_producer_health, base_url
                    )
                    watchdog.observe_activity(activity_marker, now=now)
                except Exception:
                    # A transient health request failure should not tear down active
                    # sandboxes. The no-progress deadline still provides recovery.
                    logger.warning("Rollout producer health check failed", exc_info=True)
                next_health_check_at = now + health_interval_s

            action = watchdog.action(now=now, producer_running=producer_running)
            if action == "hard_timeout":
                raise RuntimeError(
                    "Rollout exceeded hard timeout before enough trainable groups "
                    f"were collected: buffered={data_buffer.get_buffer_length()}/"
                    f"{args.rollout_batch_size}, restarts={watchdog.restart_count}"
                )
            if action in {"producer_exit", "no_progress"}:
                if not watchdog.record_restart(now=now):
                    raise RuntimeError(
                        "Rollout producer recovery budget exhausted: "
                        f"reason={action}, buffered={data_buffer.get_buffer_length()}/"
                        f"{args.rollout_batch_size}, restarts={watchdog.restart_count}"
                    )
                logger.warning(
                    "Recovering rollout producer: reason=%s buffered=%d/%d restart=%d/%d",
                    action,
                    data_buffer.get_buffer_length(),
                    args.rollout_batch_size,
                    watchdog.restart_count,
                    watchdog.max_restarts,
                )
                await _restart_rollout_producer(
                    base_url,
                    args,
                    data_buffer,
                    reason=action,
                    rollout_id=rollout_id,
                )
                next_health_check_at = time.monotonic() + health_interval_s
                continue

        retry_times += 1
        batch_id = None
        batch_added = False
        try:
            remaining_groups = args.rollout_batch_size - data_buffer.get_buffer_length()
            print(f"need trainable groups: {remaining_groups}")
            await asyncio.sleep(fetch_interval_s)
            raw_results, meta_info = await get_rollout_data(api_base_url=base_url)
            batch_id = meta_info.get("batch_id") if meta_info else None
            print(
                "get rollout batch: "
                f"batch_id={batch_id}, samples={len(raw_results)}"
            )

            # 从 extra_info 中获取 weight_version，记录 fetched metrics
            for record in raw_results:
                extra_info = record.get("extra_info") or {}
                expected_policy = str(
                    os.environ.get("SAFACTORY_POLICY_ID") or ""
                ).strip()
                expected_model = str(
                    os.environ.get("SAFACTORY_POLICY_MODEL")
                    or os.environ.get("RL_MODEL")
                    or ""
                ).strip()
                if expected_policy and extra_info.get("policy_id") != expected_policy:
                    raise RuntimeError(
                        "rollout policy attribution mismatch: "
                        f"row={extra_info.get('policy_id')!r} expected={expected_policy!r}"
                    )
                if expected_model and extra_info.get("llm_model") != expected_model:
                    raise RuntimeError(
                        "rollout model attribution mismatch: "
                        f"row={extra_info.get('llm_model')!r} expected={expected_model!r}"
                    )
                record["weight_version"] = extra_info.get("weight_version", 0)
                completed_at = extra_info.get("timestamp")
                try:
                    ingest_lag_s = max(0.0, time.time() - float(completed_at))
                except (TypeError, ValueError):
                    ingest_lag_s = None
                _timing_emit(
                    "rollout_candidate_fetched",
                    rollout_id=rollout_id,
                    batch_id=batch_id,
                    uid=record.get("uid"),
                    instance_id=record.get("instance_id"),
                    session_id=extra_info.get("session_id"),
                    group_id=extra_info.get("group_id"),
                    reward=record.get("reward"),
                    weight_version=record["weight_version"],
                    completed_at=completed_at,
                    ingest_lag_s=round(ingest_lag_s, 3)
                    if ingest_lag_s is not None
                    else None,
                    steps=extra_info.get("steps"),
                    truncated=bool(extra_info.get("truncated")),
                    finish_reason=extra_info.get("finish_reason"),
                )
                metrics.record(
                    "fetched/reward", float(record.get("reward", 0)), AggType.MEAN
                )
                metrics.record(
                    "fetched/weight_version",
                    float(record["weight_version"]),
                    AggType.MEAN,
                )
            metrics.record("fetched/count", float(len(raw_results)), AggType.SUM)

            # 按 instance_id 分组
            grouped_results = group_by_instance_id(raw_results)

            # 按 group 过滤：group 中所有 sample 都必须符合版本要求
            valid_groups = []
            for group in grouped_results:
                rewards = [record.get("reward") for record in group]
                if dapo_filter_enabled and len(set(rewards)) == 1:
                    logger.info(
                        f"Filtered out group with rewards={rewards}, "
                        f"current_version={current_version}"
                    )
                    continue
                if all(
                    current_version - record.get("weight_version", 0) <= off_by_n
                    for record in group
                ):
                    valid_groups.append(group)
                else:
                    # 记录被过滤的 group 信息
                    versions = [record.get("weight_version", 0) for record in group]
                    logger.info(
                        f"Filtered out group with weight_versions={versions}, "
                        f"current_version={current_version}, off_by_n={off_by_n}"
                    )

            print(f"✅ Valid groups collected this round: {len(valid_groups)}")

            sample_results = []
            touched_session_ids = set()
            try:
                flat_records = [
                    record for group_record in valid_groups for record in group_record
                ]
                for record in flat_records:
                    session_id = record["extra_info"].get("session_id", "")
                    if session_id:
                        touched_session_ids.add(session_id)

                loop = asyncio.get_running_loop()
                traininfo_executor = _get_traininfo_executor()
                training_info_results = await asyncio.gather(
                    *(
                        loop.run_in_executor(
                            traininfo_executor, _get_record_training_info, record
                        )
                        for record in flat_records
                    ),
                    return_exceptions=True,
                )

                result_offset = 0
                for group_record in valid_groups:
                    group_results = []
                    drop_group = False
                    group_training_infos = training_info_results[
                        result_offset : result_offset + len(group_record)
                    ]
                    result_offset += len(group_record)

                    for record, training_info in zip(
                        group_record, group_training_infos
                    ):
                        oai_messages = record["messages"]
                        session_id = record["extra_info"].get("session_id", "")
                        group_id = record["extra_info"].get("group_id", "")
                        if isinstance(training_info, Exception):
                            logger.error(
                                "Drop rollout group due to sample assembly error: instance_id=%s session_id=%s group_id=%s",
                                record.get("instance_id"),
                                session_id,
                                group_id,
                                exc_info=(
                                    type(training_info),
                                    training_info,
                                    training_info.__traceback__,
                                ),
                            )
                            drop_group = True
                            break

                        try:
                            max_length = _llm_proxy_module.STATE.max_length
                            tokens = training_info["tokens"]
                            response_mask = training_info["response_mask"]
                            _messages_str = training_info["messages_str"]
                            mm_train_inputs = training_info["mm_train_inputs"]
                            if not tokens and not response_mask and _messages_str == "":
                                logger.warning(
                                    "Drop rollout group due to unmatched trajectory: instance_id=%s session_id=%s group_id=%s",
                                    record.get("instance_id"),
                                    session_id,
                                    group_id,
                                )
                                # A stored trajectory that no longer matches what was
                                # generated starves training while every row still looks
                                # healthy in the database. Keep it on the dashboard.
                                metrics.record(
                                    "dropped/unmatched_trajectory", 1.0, AggType.SUM
                                )
                                drop_group = True
                                break
                            if max_length is not None and len(tokens) > max_length:
                                tokens = tokens[:max_length]
                                response_mask = response_mask[:max_length]

                            token_ids, loss_mask, response_length = (
                                build_loss_mask_from_response_mask(
                                    tokens, response_mask
                                )
                            )
                            # Prompt-only trajectories (including those whose
                            # response was removed by max_length clipping) have
                            # no terminal token for PPO's reward/GAE computation.
                            # Reject the whole group and keep collecting until
                            # the requested trainable batch is full. The fetched
                            # batch is still acknowledged below, so this invalid
                            # trajectory is not replayed on every poll.
                            if response_length == 0:
                                logger.warning(
                                    "Drop rollout group due to empty response: instance_id=%s session_id=%s group_id=%s total_tokens=%d max_length=%s",
                                    record.get("instance_id"),
                                    session_id,
                                    group_id,
                                    len(token_ids),
                                    max_length,
                                )
                                metrics.record(
                                    "dropped/empty_response", 1.0, AggType.SUM
                                )
                                drop_group = True
                                break
                            write_debug_to_file(
                                tokenizer,
                                rollout_id,
                                record,
                                oai_messages,
                                token_ids,
                                loss_mask,
                                response_length,
                            )

                            metadata = dict(record["extra_info"])
                            sample = Sample(
                                index=record["instance_id"],
                                prompt=record["uid"],
                                tokens=token_ids,
                                response_length=response_length,
                                reward=record["reward"],
                                status=(
                                    Sample.Status.COMPLETED
                                    if "finish_reason" not in record["extra_info"]
                                    or record["extra_info"]["finish_reason"] != "length"
                                    else Sample.Status.TRUNCATED
                                ),
                                loss_mask=loss_mask,
                                metadata=metadata,
                            )

                            _timing_emit(
                                "rollout_candidate_assembled",
                                rollout_id=rollout_id,
                                batch_id=batch_id,
                                uid=record.get("uid"),
                                instance_id=record.get("instance_id"),
                                session_id=session_id,
                                group_id=group_id,
                                reward=record.get("reward"),
                                weight_version=metadata.get("weight_version"),
                                total_tokens=len(token_ids),
                                response_tokens=response_length,
                                truncated=bool(metadata.get("truncated")),
                                finish_reason=metadata.get("finish_reason"),
                            )

                            if mm_train_inputs is not None:
                                sample.multimodal_train_inputs = mm_train_inputs

                            group_results.append(sample)
                        except Exception:
                            logger.exception(
                                "Drop rollout group due to sample assembly error: instance_id=%s session_id=%s group_id=%s",
                                record.get("instance_id"),
                                session_id,
                                group_id,
                            )
                            drop_group = True
                            break

                    if drop_group:
                        continue
                    sample_results.append(group_results)
            finally:
                if TRAJECTORY_MASK_BUILDER is not None:
                    for session_id in touched_session_ids:
                        TRAJECTORY_MASK_BUILDER.clear_session(session_id)
            data_buffer.add_samples(sample_results)
            if watchdog is not None:
                watchdog.observe(
                    data_buffer.get_buffer_length(), now=time.monotonic()
                )
            batch_added = True
            if meta_info:
                finished_groups_instance_id_list.extend(
                    meta_info.get("finished_groups", [])
                )
            if batch_id:
                response = requests.post(
                    f"{base_url}/ack_rollout_data",
                    json={"batch_id": batch_id},
                    timeout=30,
                )
                response.raise_for_status()
            print(
                "✅ Trainable groups added this round: "
                f"{len(sample_results)}, buffer length: {data_buffer.get_buffer_length()}/{args.rollout_batch_size}"
            )

        except Exception as err:
            if isinstance(err, requests.RequestException) and batch_added and batch_id:
                raise RuntimeError("Rollout batch acknowledgement failed") from err
            print(
                f"[get_rollout_data] Failed to get rollout data: {err}, retry times: {retry_times}"
            )

    if finished_groups_instance_id_list:
        data_buffer.update_metadata({str(rollout_id): finished_groups_instance_id_list})

    print("finally buffered trainable group count: ", data_buffer.get_buffer_length())
    if data_buffer.get_buffer_length() < args.rollout_batch_size:
        raise RuntimeError(
            "Insufficient trainable rollout groups after filtering and trajectory matching: "
            f"buffer_length={data_buffer.get_buffer_length()}, required={args.rollout_batch_size}"
        )

    buffered_before_consume = data_buffer.get_buffer_length()
    final_return_results = data_buffer.get_samples(args.rollout_batch_size)
    _timing_emit(
        "rollout_batch_sealed",
        rollout_id=rollout_id,
        required_groups=args.rollout_batch_size,
        consumed_groups=len(final_return_results),
        buffered_groups=buffered_before_consume,
        leftover_groups=data_buffer.get_buffer_length(),
        candidate_pool_size=int(os.environ.get("AIEVOBOX_POOL_SIZE") or 0),
        collection_time_s=round(_timing_now() - collection_started, 3),
    )
    for group in final_return_results:
        for sample in group:
            if sample.reward is None:
                raise RuntimeError(
                    "Encountered reward=None after rollout assembly. "
                    "The rollout buffer is likely underfilled."
                )
            metrics.record("used/reward", float(sample.reward), AggType.MEAN)
            metrics.record(
                "used/response_length", float(sample.response_length), AggType.MEAN
            )
            meta = getattr(sample, "metadata", {}) or {}
            metrics.record(
                "used/weight_version",
                float(meta.get("weight_version", 0)),
                AggType.MEAN,
            )
    metrics.record(
        "used/count", float(sum(len(g) for g in final_return_results)), AggType.SUM
    )
    metrics.push(step=rollout_id)

    # Colocate runs must release inference resources before training.
    colocate = colocate_enabled(os.environ.get("SLIME_COLOCATE", "false"))
    if colocate:
        try:
            stop_url = f"{base_url}/stop_rollout"
            resp = requests.post(stop_url, timeout=_stop_rollout_http_timeout_s())
            if resp.status_code == 200:
                logger.info(
                    "[generate_rollout] Stopped candidate producer after sealed batch"
                )
                print(f"[generate_rollout] Stopped all envs before returning data")
            else:
                logger.warning(
                    f"[generate_rollout] stop_rollout returned HTTP {resp.status_code}"
                )
        except Exception as e:
            logger.warning(f"[generate_rollout] Failed to stop envs: {e}")

        # Abort residual pending requests on all SGLang workers.
        # Even though envs are killed, there may be requests that envs sent
        # just before being killed, still sitting in SGLang's queue. These
        # residual requests (especially long generations with max_tokens=32768)
        # would keep the scheduler busy for minutes, causing flush_cache to
        # time out. Aborting them ensures the scheduler becomes idle quickly.
        # This mirrors slime's original abort() in sglang_rollout.py.
        try:
            router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
            # Try /workers first (sglang_router > 0.2.1), fall back to /list_workers
            worker_urls = None
            try:
                resp = requests.get(f"{router_url}/workers", timeout=10)
                if resp.status_code == 200:
                    worker_urls = [w["url"] for w in resp.json().get("workers", [])]
            except Exception:
                pass
            if not worker_urls:
                resp = requests.get(f"{router_url}/list_workers", timeout=10)
                if resp.status_code == 200:
                    worker_urls = resp.json().get("urls", [])

            if worker_urls:
                for url in worker_urls:
                    try:
                        requests.post(
                            f"{url}/abort_request",
                            json={"abort_all": True},
                            timeout=10,
                        )
                    except Exception as e:
                        logger.warning(
                            f"[generate_rollout] abort failed for {url}: {e}"
                        )
                logger.info(
                    f"[generate_rollout] Aborted residual requests on "
                    f"{len(worker_urls)} SGLang workers"
                )
                print(
                    f"[generate_rollout] Aborted residual requests on {len(worker_urls)} workers"
                )
            else:
                logger.warning(
                    "[generate_rollout] No SGLang worker URLs found to abort"
                )
        except Exception as e:
            logger.warning(f"[generate_rollout] Failed to abort SGLang workers: {e}")

        # Give SGLang a moment to process the abort and clean up
        time.sleep(3)
    return final_return_results


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    """Generate rollout for both training and evaluation."""
    global START_ROLLOUT, _prev_rollout_end, _prev_rollout_step_ts

    # Initialize tokenizer + processor + llm_proxy HTTP server (once).
    # Must happen BEFORE start_rollout, because buffer_server will launch
    # AIEvoBox environments that immediately connect to the HTTP server.
    _init_llm_proxy_server(args)

    if evaluation:
        # Slime calls eval() synchronously from the training loop.  Returning
        # the native eval output here makes the pause/resume behavior explicit
        # and avoids running the training-buffer assembly below.
        return run(_generate_validation_rollout(args, rollout_id))

    if START_ROLLOUT:
        metadata = data_buffer.get_metadata()
        start_inform = start_rollout(
            args.rollout_buffer_url, args, metadata, rollout_id
        )
        print(f"start rollout with payload: {start_inform}")
        print(f"start rollout id: {rollout_id}")
        START_ROLLOUT = False
    elif restart_launcher_each_step(
        evaluation=evaluation,
        colocate=colocate_enabled(os.environ.get("SLIME_COLOCATE", "false")),
    ):
        # Colocate rollout releases its launcher after each batch, so the next
        # optimizer step needs a fresh producer.
        try:
            requests.post(
                f"{args.rollout_buffer_url}/stop_rollout",
                timeout=_stop_rollout_http_timeout_s(),
            )
            logger.info(
                f"[generate_rollout] Stopped old launcher before rollout_id={rollout_id}"
            )
        except Exception as e:
            logger.warning(
                f"[generate_rollout] stop_rollout before restart failed: {e}"
            )
        metadata = data_buffer.get_metadata()
        start_inform = start_rollout(
            args.rollout_buffer_url, args, metadata, rollout_id
        )
        print(f"restart rollout for rollout_id={rollout_id}: {start_inform}")

    rollout_start = _timing_now()
    # train_time = time slime spent on the GRPO update + ckpt between the end
    # of the previous rollout call and the start of this one (None for step 0).
    train_time_s = (
        (rollout_start - _prev_rollout_end) if _prev_rollout_end is not None else None
    )

    sample_groups = run(
        generate_rollout_async(args, rollout_id, data_buffer, evaluation)
    )
    sample_groups = run(attach_teacher_log_probs(args, sample_groups))
    rollout_end = _timing_now()
    _step_ts = time.time()
    _wu_interval = (
        round(_step_ts - _prev_rollout_step_ts, 3)
        if _prev_rollout_step_ts is not None
        else None
    )
    _timing_emit(
        "rollout_step",
        rollout_id=rollout_id,
        rollout_time_s=round(rollout_end - rollout_start, 3),
        train_time_s=round(train_time_s, 3) if train_time_s is not None else None,
        weight_update_interval_s=_wu_interval,
        global_batch_size=int(os.environ.get("RL_GLOBAL_BATCH_SIZE") or 0),
        rollout_batch_size=int(os.environ.get("SLIME_ROLLOUT_BATCH_SIZE") or 0),
        num_groups=len(sample_groups) if sample_groups is not None else None,
    )
    _prev_rollout_step_ts = _step_ts
    _prev_rollout_end = rollout_end
    return sample_groups
