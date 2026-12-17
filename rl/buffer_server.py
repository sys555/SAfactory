import asyncio
import atexit
import copy
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import numpy as np
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit
from urllib.request import Request as URLRequest, urlopen

# Add rl directory to path for utils import
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from utils import get_env
import gateway_autostart
from process_control import stop_process_gracefully
from responses_adapter import (
    ResponsesProtocolError,
    stored_step_messages,
)
from rollout_groups import accumulate_group_batch
from rollout_ids import launcher_skip_group_args, normalize_group_ids
from rollout_activity import read_rollout_activity
from rollout_progress import RolloutProgress, checkpoint_path, database_identity
from timing_log import emit as timing_emit

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

# Add AIEvoBox to path
AIEVOBOX_ROOT = get_env("AIEVOBOX_ROOT")
if AIEVOBOX_ROOT not in sys.path:
    sys.path.insert(0, AIEVOBOX_ROOT)

from core.data_manager.manager import DataManager

# Setup logging — write into the per-run directory (same place as slime.log,
# e.g. logs/patcheval_qwen3_8_27b/20260825-221716/) so each run's logs are
# co-located instead of appending to a flat cross-run file. run_buffer_server.sh
# exports AIEVOBOX_RUN_DIR (from .current_run or a fresh timestamp) before
# launching us; fall back to the flat logs/ dir if it isn't set.
_RUN_DIR = os.environ.get("AIEVOBOX_RUN_DIR", "").strip()
LOG_DIR = _RUN_DIR or os.path.join(AIEVOBOX_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "buffer_server.log")
# Co-locate the gateway's own log in the run dir too. The gateway subprocess
# (launched below via gateway_autostart) inherits this env and reads
# SAFACTORY_GATEWAY_LOG_PATH at startup (gateway/__main__.py). Only override
# when running per-run (don't clobber an explicit user override).
if _RUN_DIR and not os.environ.get("SAFACTORY_GATEWAY_LOG_PATH"):
    os.environ["SAFACTORY_GATEWAY_LOG_PATH"] = os.path.join(LOG_DIR, "gateway.log")

logger = logging.getLogger("buffer_server")
logger.setLevel(logging.DEBUG)

# File handler with rotation
file_handler = RotatingFileHandler(
    LOG_FILE, maxBytes=50 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
)
logger.addHandler(file_handler)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
)
logger.addHandler(console_handler)

logger.info(f"Buffer Server logging to: {LOG_FILE}")

app = FastAPI(title="Rollout Buffer Server", debug=True)

# Track subprocesses
aievobox_process: Optional[subprocess.Popen] = None
LAUNCHER_STOP_TIMEOUT_S = float(
    os.environ.get("AIEVOBOX_LAUNCHER_STOP_TIMEOUT_S", "120") or 120
)

# Ensure the auto-started gateway is torn down when buffer_server exits.
atexit.register(gateway_autostart.stop)

# DataManager for querying the database
data_manager: Optional[DataManager] = None

progress: Optional[RolloutProgress] = None
inflight_batch: Optional["BufferResponse"] = None
inflight_group_ids: set[str] = set()
buffer_lock = asyncio.Lock()

# Group size (set by /start_rollout)
group_size: int = 1
# Synchronous validation temporarily overrides the normal training batch
# settings.  They are reset whenever the next training producer starts.
active_batch_size: Optional[int] = None
active_evaluation: bool = False
producer_ready: bool = False
producer_starting: bool = False
producer_start_error: Optional[str] = None
producer_start_event = threading.Event()
producer_cancel_event = threading.Event()
producer_lifecycle_lock = threading.Lock()
active_rollout_id: Optional[int] = None


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _dual_policy_enabled() -> bool:
    return _env_flag("SAFACTORY_DUAL_POLICY_PPO")


def _consumer_only() -> bool:
    return _env_flag("SAFACTORY_BUFFER_CONSUMER_ONLY")


def _dual_job_session() -> str:
    value = str(os.environ.get("AIEVOBOX_JOB_SESSION") or "").strip()
    if _dual_policy_enabled() and not value:
        raise RuntimeError("AIEVOBOX_JOB_SESSION is required for dual-policy PPO")
    return value


def _dual_marker(rollout_id: int, policy_id: str, state: str) -> Path:
    root = str(os.environ.get("SAFACTORY_DUAL_POLICY_COORD_ROOT") or "").strip()
    if not root:
        raise RuntimeError("SAFACTORY_DUAL_POLICY_COORD_ROOT is required")
    if rollout_id < 0 or not policy_id or state not in {"ready", "sealed"}:
        raise RuntimeError("invalid dual-policy barrier marker")
    return Path(root) / f"rollout-{rollout_id}" / f"{policy_id}.{state}"


def _publish_dual_marker(rollout_id: int, state: str) -> None:
    policy_id = str(os.environ.get("SAFACTORY_POLICY_ID") or "").strip()
    marker = _dual_marker(rollout_id, policy_id, state)
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_name(f".{marker.name}.{os.getpid()}.tmp")
    temporary.write_text(_dual_job_session() + "\n", encoding="utf-8")
    os.replace(temporary, marker)


def _wait_dual_marker(rollout_id: int, policy_id: str, state: str) -> None:
    marker = _dual_marker(rollout_id, policy_id, state)
    timeout_s = float(os.environ.get("SAFACTORY_DUAL_POLICY_BARRIER_TIMEOUT_S") or 1800)
    deadline = time.monotonic() + timeout_s
    expected = _dual_job_session()
    while time.monotonic() < deadline:
        try:
            if marker.read_text(encoding="utf-8").strip() == expected:
                return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(
        f"dual-policy barrier timed out: rollout={rollout_id} "
        f"policy={policy_id} state={state}"
    )


def _wait_dual_peer_proxy() -> None:
    peer_base = str(os.environ.get("RL_OPPONENT_BASE_URL") or "").strip()
    parsed = urlsplit(peer_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError("dual-policy peer proxy URL is invalid")
    health_url = f"{parsed.scheme}://{parsed.netloc}/health"
    timeout_s = float(os.environ.get("SAFACTORY_DUAL_POLICY_BARRIER_TIMEOUT_S") or 1800)
    deadline = time.monotonic() + timeout_s
    last_error = "not ready"
    while time.monotonic() < deadline:
        try:
            with urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    return
                last_error = f"HTTP {response.status}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(1)
    raise TimeoutError(
        f"dual-policy peer proxy did not become healthy at {health_url}: {last_error}"
    )


@app.middleware("http")
async def set_body_size(request: Request, call_next):
    request._body_size_limit = 1_073_741_824  # 1GB
    response = await call_next(request)
    return response


class BufferResponse(BaseModel):
    success: bool
    message: str = ""
    data: Optional[Dict[str, Any]] = None


class BatchAck(BaseModel):
    batch_id: str


def _parse_timestamp(ts: Optional[str]) -> Optional[float]:
    """Parse timestamp string to float."""
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except Exception:
        try:
            return float(ts)
        except Exception:
            return None


def _required_gateway_base_url() -> str:
    gateway_base_url = (
        str(os.environ.get("AIEVOBOX_GATEWAY_BASE_URL") or "").strip().rstrip("/")
    )
    if not gateway_base_url:
        raise RuntimeError(
            "AIEVOBOX_GATEWAY_BASE_URL is required; the llm_proxy cannot be used as a gateway"
        )
    return gateway_base_url


def wait_for_public_gateway(gateway_base_url: str) -> None:
    """Wait until the public route reaches this exact Gateway process."""
    timeout_s = float(
        os.environ.get("AIEVOBOX_PUBLIC_GATEWAY_READY_TIMEOUT_S", "0") or 0
    )
    if timeout_s <= 0:
        return

    expected_instance_id = str(
        os.environ.get("SAFACTORY_GATEWAY_INSTANCE_ID") or ""
    ).strip()
    if not expected_instance_id:
        raise RuntimeError(
            "SAFACTORY_GATEWAY_INSTANCE_ID is required when public Gateway waiting is enabled"
        )

    parsed = urlsplit(gateway_base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError(f"invalid public Gateway URL: {gateway_base_url!r}")
    ready_url = f"{parsed.scheme}://{parsed.netloc}/readyz"
    poll_s = max(
        0.1,
        float(os.environ.get("AIEVOBOX_PUBLIC_GATEWAY_POLL_INTERVAL_S", "5") or 5),
    )
    deadline = time.monotonic() + timeout_s
    next_log_at = 0.0
    last_error = "no response"

    while True:
        try:
            probe_url = f"{ready_url}?probe={uuid.uuid4().hex}"
            probe = URLRequest(probe_url, headers={"Cache-Control": "no-cache"})
            with urlopen(probe, timeout=min(5.0, max(1.0, poll_s))) as response:
                body = response.read().decode("utf-8", errors="replace")
                payload = json.loads(body)
                actual_instance_id = str(payload.get("instance_id") or "").strip()
                if response.status == 200 and actual_instance_id == expected_instance_id:
                    logger.info(
                        "Public Gateway route verified: %s instance_id=%s",
                        ready_url,
                        expected_instance_id,
                    )
                    return
                last_error = (
                    f"status={response.status} instance_id={actual_instance_id or '<missing>'}"
                )
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        now = time.monotonic()
        if now >= deadline:
            raise RuntimeError(
                "public Gateway route did not reach this rank 0 Gateway within "
                f"{timeout_s:.0f}s: url={ready_url} expected_instance_id="
                f"{expected_instance_id} last_error={last_error}"
            )
        if now >= next_log_at:
            logger.info(
                "Waiting for public Gateway binding: url=%s expected_instance_id=%s "
                "last_error=%s",
                ready_url,
                expected_instance_id,
                last_error,
            )
            next_log_at = now + 30.0
        time.sleep(min(poll_s, max(0.0, deadline - now)))


def launcher_runtime_args(mode: str) -> List[str]:
    """Return mode-specific and capacity arguments for ``launcher.py``."""
    normalized_mode = str(mode or "docker").strip().lower()
    args: List[str] = []
    if normalized_mode == "rjob":
        rjob_config = str(get_env("AIEVOBOX_RJOB_CONFIG") or "").strip()
        if rjob_config:
            args.extend(["--rjob-config", rjob_config])
    elif normalized_mode == "sandbox":
        sandbox_config = str(get_env("AIEVOBOX_SANDBOX_CONFIG") or "").strip()
        if sandbox_config:
            args.extend(["--sandbox-config", sandbox_config])

    pool_multiplier = str(get_env("AIEVOBOX_POOL_MULTIPLIER") or "").strip()
    if pool_multiplier:
        args.extend(["--multiplier", pool_multiplier])
    max_workers = str(get_env("AIEVOBOX_MAX_WORKERS") or "").strip()
    if max_workers:
        args.extend(["--max-workers", max_workers])
    episode_start_wave_size = str(
        get_env("AIEVOBOX_EPISODE_START_WAVE_SIZE") or ""
    ).strip()
    if episode_start_wave_size:
        args.extend(["--episode-start-wave-size", episode_start_wave_size])
    episode_start_wave_interval_s = str(
        get_env("AIEVOBOX_EPISODE_START_WAVE_INTERVAL_S") or ""
    ).strip()
    if episode_start_wave_interval_s:
        args.extend(
            ["--episode-start-wave-interval-s", episode_start_wave_interval_s]
        )
    return args


def _assistant_message_from_stored_response(response: Any) -> Optional[Dict[str, Any]]:
    """Rebuild this step's assistant turn from ``session_steps.response``.

    What the column holds depends on the storage backend: the whole chat
    completion envelope on sqlite, the extracted message on cloud, and plain
    assistant text on legacy rows. All three resolve to the same turn here.

    The message is returned verbatim. The training-side mask builder compares
    every non-``content`` key for exact equality against the turn it generated,
    so neither dropping fields nor synthesizing them is safe -- an unexpected
    shape must fail loudly instead of matching by luck.
    """
    if not response:
        return None

    payload: Any = response
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            # Legacy rows store the assistant text directly.
            return {"role": "assistant", "content": response}

    if isinstance(payload, dict):
        if payload.get("role"):
            return payload
        # The sqlite backend persists the whole envelope. Reading the message
        # back out is what keeps those trajectories trainable at all.
        choices = payload.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                message = choice.get("message") if isinstance(choice, dict) else None
                if isinstance(message, dict) and message.get("role"):
                    return message
        return None
    if isinstance(payload, list):
        return next(
            (item for item in payload if isinstance(item, dict) and item.get("role")),
            None,
        )
    return None


def _responses_messages_from_stored_step(
    row: Dict[str, Any], fallback_messages: Any
) -> List[Dict[str, Any]]:
    """Rebuild canonical chat messages from a persisted Responses API step."""
    return stored_step_messages(
        row.get("request"), row.get("response"), fallback_messages
    )


def _build_item_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a database row to the expected item format.

    Accepts the raw format from list_terminal_steps_for_sessions (keys
    ``messages``/``prompt``, ``meta_json``/``env_state``, ``session_id``/``env_id``,
    ``created_at``/``session_end_time``, ``is_truncated``/``truncated``).
    """
    # Parse stored prompt (JSON serialized messages list)
    prompt_str = row.get("prompt") or row.get("messages", "")
    if isinstance(prompt_str, str):
        base_messages = json.loads(prompt_str) if prompt_str else []
    else:
        base_messages = prompt_str
    session_id = row.get("session_id", "")
    env_id = row.get("env_id") or session_id
    group_id = row.get("group_id", "")
    llm_model = str(row.get("llm_model") or "")
    expected_model = str(
        os.environ.get("SAFACTORY_POLICY_MODEL") or os.environ.get("RL_MODEL") or ""
    ).strip()
    if expected_model and llm_model != expected_model:
        raise ValueError(
            f"trajectory policy mismatch: row={llm_model!r}, expected={expected_model!r}"
        )
    policy_id = str(os.environ.get("SAFACTORY_POLICY_ID") or "default").strip()

    # 从 env_state / meta_json 中解析 weight_version
    weight_version = 0
    env_state_raw = row.get("env_state") or row.get("meta_json")
    env_state: Dict[str, Any] = {}
    if env_state_raw:
        try:
            env_state = (
                json.loads(env_state_raw)
                if isinstance(env_state_raw, str)
                else env_state_raw
            )
            if not isinstance(env_state, dict):
                env_state = {}
            raw_weight_version = env_state.get("weight_version")
            if raw_weight_version is not None:
                weight_version = int(raw_weight_version)
        except (TypeError, ValueError, json.JSONDecodeError):
            weight_version = 0

    if env_state.get("endpoint") == "responses":
        try:
            messages = _responses_messages_from_stored_step(row, base_messages)
        except ResponsesProtocolError as exc:
            raise ValueError(f"invalid stored Responses trajectory: {exc}") from exc
    else:
        messages = list(base_messages or [])
        # ``prompt`` holds the request-side history; this step's own assistant
        # turn lives in ``response``.
        if assistant := _assistant_message_from_stored_response(
            row.get("response", "")
        ):
            messages.append(assistant)

    truncated = row.get("truncated", row.get("is_truncated", False))
    end_time = row.get("session_end_time") or row.get("created_at")
    extra_info = {
        "timestamp": _parse_timestamp(end_time)
        or _parse_timestamp(row.get("timestamp"))
        or time.time(),
        "steps": row.get("step_id", 0),
        # 注意：finish_reason 与 truncated 不完全等价，finish_reason 仅用于训练侧标记截断状态
        "finish_reason": "length" if truncated else "stop",
        "session_id": session_id,
        "env_id": env_id,
        "group_id": group_id,
        "weight_version": weight_version,
        "truncated": truncated,
        "policy_id": policy_id,
        "llm_model": llm_model,
    }

    return {
        "uid": str(uuid.uuid4()),
        "instance_id": str(group_id),
        "messages": messages,
        "reward": float(row.get("reward", 0.0)),
        "extra_info": extra_info,
    }


async def fetch_new_items_from_db(limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Scan new envs and retry completed envs until Slime acknowledges them."""
    if data_manager is None or progress is None:
        return []

    try:
        policy_model = str(
            os.environ.get("SAFACTORY_POLICY_MODEL")
            or os.environ.get("RL_MODEL")
            or ""
        ).strip()
        rows = await progress.terminal_rows(
            data_manager,
            page_size=limit or 500,
            llm_model=policy_model or None,
        )
    except Exception as e:
        logger.error(f"fetch finished env rows error: {e}")
        return []

    items = []
    for row in rows:
        try:
            item = _build_item_from_row(row)
            items.append(item)
        except Exception as e:
            logger.error(f"Error building item from row: {e}")
            continue

    return items


@app.post("/get_rollout_data", response_model=BufferResponse)
async def get_rollout_data(request: Request):
    global inflight_batch, inflight_group_ids
    async with buffer_lock:
        if not producer_ready:
            return BufferResponse(
                success=False,
                message="Rollout producer is still initializing",
                data={"data": [], "meta_info": {}},
            )
        if inflight_batch is not None:
            return inflight_batch
        return await _create_rollout_batch()


async def _create_rollout_batch() -> BufferResponse:
    global inflight_batch, inflight_group_ids
    global_batch = active_batch_size or int(get_env("RL_GLOBAL_BATCH_SIZE") or 0)
    if global_batch > 0 and group_size > 0 and global_batch % group_size:
        raise ValueError("RL_GLOBAL_BATCH_SIZE must be divisible by group_size")
    new_items = await fetch_new_items_from_db(limit=None)
    ready_groups, finished_ids = accumulate_group_batch(
        {}, new_items, group_size=group_size,
        required_groups=global_batch // group_size if group_size else 0,
        # Slime owns reward/version filtering and accumulates trainable groups.
        # Return every complete group found by this scan instead of waiting for
        # an entire global batch, which can over-collect after filtering.
        stream_ready_groups=not active_evaluation,
    ) if global_batch > 0 and group_size > 0 else ([], [])

    # Log durable acknowledgement status.
    logger.info(
        "new_items=%d, ready_groups=%d, acked_groups=%d",
        len(new_items), len(ready_groups),
        len(progress.acked_groups) if progress else 0,
    )

    # Flatten groups to items
    ready_items = [item for _, group in ready_groups for item in group]
    rewards = [float(item.get("reward", 0.0)) for item in ready_items]

    total_samples = len(ready_items)
    avg_reward = sum(rewards) / len(rewards) if rewards else 0.0

    # 统计权重版本信息，用于后续在 Slime 侧计算数据 age
    weight_versions: List[int] = []
    for item in ready_items:
        extra = item.get("extra_info") or {}
        wv = extra.get("weight_version", 0)
        try:
            weight_versions.append(int(wv))
        except Exception:
            weight_versions.append(0)

    if weight_versions:
        max_wv = max(weight_versions)
        mean_wv = sum(weight_versions) / len(weight_versions)
    else:
        max_wv = 0.0
        mean_wv = 0.0
    finished_groups = list(sorted(set(finished_ids)))
    batch_id = uuid.uuid4().hex if ready_items else None

    meta_info = {
        "total_samples": total_samples,
        "avg_reward": avg_reward,
        "finished_groups": finished_groups,
        "avg_weight_version": mean_wv,
        "max_weight_version": max_wv,
        "batch_id": batch_id,
    }

    if total_samples == 0:
        return BufferResponse(
            success=False,
            message="No data available to read",
            data={"data": [], "meta_info": meta_info},
        )

    logger.info(f"Returning {total_samples} items")

    response = BufferResponse(
        success=True,
        message=f"Successfully read {total_samples} items",
        data={"data": ready_items, "meta_info": meta_info},
    )
    inflight_group_ids = {group_id for group_id, _ in ready_groups}
    inflight_batch = response
    return response


@app.post("/ack_rollout_data")
async def ack_rollout_data(ack: BatchAck):
    global inflight_batch, inflight_group_ids
    async with buffer_lock:
        if progress is not None and progress.last_acked_batch == ack.batch_id:
            return {"message": "Rollout batch already acknowledged"}
        current = (inflight_batch.data or {}).get("meta_info", {}) if inflight_batch else {}
        if current.get("batch_id") != ack.batch_id:
            raise HTTPException(status_code=409, detail="Unknown rollout batch")
        if progress is None:
            raise HTTPException(status_code=503, detail="Rollout progress is not initialized")
        progress.acknowledge(ack.batch_id, inflight_group_ids)
        inflight_batch = None
        inflight_group_ids = set()
    return {"message": "Rollout batch acknowledged"}


async def init_data_manager(
    job_session: str, storage_type: str, db_url: str, restart_training: bool = False
):
    """Initialize the DataManager for querying the database."""
    global data_manager, progress, inflight_batch, inflight_group_ids
    data_manager = DataManager(
        job_id=job_session, storage_type=storage_type, db_url=db_url
    )
    await data_manager.init()
    progress = RolloutProgress.load(
        checkpoint_path(LOG_DIR, db_url),
        db_url=db_url,
        job_session=job_session,
    )
    if restart_training and not progress.loaded:
        await progress.skip_existing_finished(data_manager)
    progress.save()
    inflight_batch = None
    inflight_group_ids = set()
    logger.info(
        f"DataManager initialized with {storage_type} DB: {db_url}, job_session: {job_session}"
    )


def start_aievobox_process(data: dict):
    """Start AIEvoBox launcher.py as a subprocess.

    NOTE: LLM Proxy is now hosted in-process by slime_generator.
    It must already be running before this function is called.
    """
    global \
        aievobox_process, \
        group_size, \
        data_manager, \
        active_batch_size, \
        active_evaluation, \
        producer_ready, \
        active_rollout_id

    active_evaluation = bool(data.get("evaluation", False))
    # Set group size (num_repeat_per_sample).  Validation is deliberately
    # one trajectory per task so its rows cannot be mistaken for PPO groups.
    group_size = int(data.get("group_size") or data.get("num_repeat_per_sample", 16))
    active_batch_size = int(data.get("batch_size") or 0) or None
    active_rollout_id = int(data.get("rollout_id", -1))
    if _dual_policy_enabled() and active_rollout_id < 0:
        raise RuntimeError("dual-policy rollout requires a non-negative rollout_id")

    restart_training = data.get("restart_training", False)

    # Database path
    storage_type = os.environ.get("STORAGE_TYPE", "sqlite")
    default_db_url = os.environ.get("AIEVOBOX_DB_URL", f"sqlite:///{AIEVOBOX_ROOT}/rl/rl.db")
    db_url = str(data.get("db_url") or default_db_url)
    state_path = checkpoint_path(LOG_DIR, db_url)
    saved_session = None
    if state_path.exists():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        if saved.get("db_url") == db_url and saved.get("db_identity") == database_identity(db_url):
            saved_session = saved.get("job_session")
    job_session = str(
        data.get("job_session")
        or _dual_job_session()
        or saved_session
        or uuid.uuid4().hex
    )
    gateway_base_url = _required_gateway_base_url()

    # Run async init in a new event loop (since we're in a thread)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(
            init_data_manager(
                job_session=job_session,
                storage_type=storage_type,
                db_url=db_url,
                restart_training=restart_training,
            )
        )
    finally:
        loop.close()
    if producer_cancel_event.is_set():
        raise RuntimeError("producer startup cancelled before launcher creation")

    if _dual_policy_enabled():
        _publish_dual_marker(active_rollout_id, "ready")
        peer_policy = str(os.environ.get("SAFACTORY_DUAL_POLICY_PEER_ID") or "").strip()
        if not peer_policy:
            raise RuntimeError("SAFACTORY_DUAL_POLICY_PEER_ID is required")
        _wait_dual_marker(active_rollout_id, peer_policy, "ready")
        _wait_dual_peer_proxy()

    # Build launcher.py command line arguments
    aievobox_root = os.environ.get("AIEVOBOX_ROOT", "/root/AIEvoBox")

    # Bring up the gateway before the launcher: it must front the llm_proxy and
    # the launcher validates gateway /readyz at startup. Idempotent across rollouts.
    if active_evaluation and not gateway_autostart.autostart_enabled():
        raise RuntimeError(
            "synchronous validation requires AIEVOBOX_GATEWAY_AUTOSTART=1 "
            "so gateway and launcher can switch to the isolated validation DB"
        )
    # The gateway's telemetry DB must be exactly the launcher DB.  This is
    # especially important for synchronous validation, which switches to an
    # isolated SQLite file between training rounds.
    gateway_autostart.ensure_started(
        aievobox_root=aievobox_root, config_dir=LOG_DIR, db_url=db_url
    )
    wait_for_public_gateway(gateway_base_url)
    if producer_cancel_event.is_set():
        raise RuntimeError("producer startup cancelled after gateway creation")

    launcher_script = os.path.join(aievobox_root, "launcher.py")
    agent_root = get_env("AIEVOBOX_AGENT_ROOT") or "env"
    if active_evaluation:
        agent_config = (
            data.get("agent_config")
            or os.environ.get("AIEVOBOX_EVAL_AGENT_CONFIG")
            or os.environ.get("PPO_VALIDATION_CONFIG")
        )
        agent_start_config = (
            data.get("agent_start_config")
            or os.environ.get("AIEVOBOX_EVAL_AGENT_START_CONFIG")
            or os.environ.get("AIEVOBOX_AGENT_START_CONFIG")
        )
    else:
        agent_config = os.environ.get("AIEVOBOX_AGENT_CONFIG")
        agent_start_config = os.environ.get("AIEVOBOX_AGENT_START_CONFIG")
    # v2 docker/rjob runs need the container startup definition (env_types). When
    # not set explicitly, derive it from the agent config path:
    # env/<name>/<name>_config.yaml -> env/<name>/<name>_start.yaml.
    if not agent_start_config and agent_config:
        derived = re.sub(r"_config\.ya?ml$", "_start.yaml", agent_config)
        if derived != agent_config and os.path.exists(derived):
            agent_start_config = derived
    mode = get_env("AIEVOBOX_MODE") or "docker"
    max_steps = int(
        data.get("max_steps")
        or (get_env("AIEVOBOX_EVAL_MAX_STEPS") if active_evaluation else get_env("AIEVOBOX_MAX_STEPS"))
        or 10
    )
    llm_model = get_env("RL_MODEL") or "default"
    llm_temperature = float(get_env("LLM_TEMPERATURE") or 1.0)
    pool_size = int(
        data.get("pool_size")
        or (get_env("AIEVOBOX_EVAL_POOL_SIZE") if active_evaluation else get_env("AIEVOBOX_POOL_SIZE"))
        or 16
    )
    rl_epoch = 1 if active_evaluation else int(get_env("RL_EPOCH") or 1)
    docker_image_archive_dir = str(
        get_env("AIEVOBOX_DOCKER_IMAGE_ARCHIVE_DIR") or ""
    ).strip()
    docker_pull_policy = str(get_env("AIEVOBOX_DOCKER_PULL_POLICY") or "never").strip()
    agent_start_timeout_s = str(get_env("AIEVOBOX_AGENT_START_TIMEOUT_S") or "").strip()
    evaluation_flag = (
        str(os.environ.get("AIEVOBOX_ENABLE_EVALUATION") or "").strip().lower()
    )
    evaluation_enabled = evaluation_flag in {"1", "true", "yes", "on"}
    skip_group_ids = normalize_group_ids(data.get("skip_instance_ids"))

    # Circuit breaker: tolerate a large batch of failures before tripping. The
    # breaker's min_samples is capped at window (simulation_worker.py), so both
    # must be raised together. Default 240 lets the first 240 episodes fail
    # without stopping scheduling (useful while the model is weak / during
    # bring-up). The consecutive-timeout limit must also be raised: the default
    # of 5 trips as soon as 5 episodes eval-timeout in a row, which is normal
    # during bring-up (e.g. npm/network flakiness in rule evaluators). Override
    # via AIEVOBOX_CIRCUIT_BREAKER_WINDOW / AIEVOBOX_CIRCUIT_BREAKER_MIN_SAMPLES /
    # AIEVOBOX_CIRCUIT_BREAKER_CONSECUTIVE_TIMEOUTS; set 0 to fall back to
    # launcher defaults (window=50, min_samples=20, consecutive=5).
    cb_window = int(get_env("AIEVOBOX_CIRCUIT_BREAKER_WINDOW") or 240)
    cb_min_samples = int(get_env("AIEVOBOX_CIRCUIT_BREAKER_MIN_SAMPLES") or 240)
    cb_consecutive_timeouts = int(
        get_env("AIEVOBOX_CIRCUIT_BREAKER_CONSECUTIVE_TIMEOUTS") or 240
    )

    # Gateway close timeout: must exceed the gateway's drain_timeout_s (30s) or
    # the runner abandons the close before the gateway finishes draining in-flight
    # LLM requests, leaving sessions unsealed (is_terminal=0) and orphaning rollout
    # groups. Default 45s > 30s drain. Override via AIEVOBOX_GATEWAY_CLOSE_TIMEOUT_S.
    gateway_close_timeout_s = float(get_env("AIEVOBOX_GATEWAY_CLOSE_TIMEOUT_S") or 45.0)

    cmd = [
        "python3",
        launcher_script,
        "--mode",
        mode,
        *launcher_runtime_args(mode),
        "--db-path",
        db_url,
        "--storage-type",
        storage_type,
        "--agent-root",
        agent_root,
        *(["--agent-config", agent_config] if agent_config else []),
        *(["--agent-start-config", agent_start_config] if agent_start_config else []),
        *(["--enable-evaluation"] if evaluation_enabled else []),
        "--gateway-base-url",
        gateway_base_url,
        "--llm-model",
        llm_model,
        "--llm-temperature",
        str(llm_temperature),
        "--max-steps",
        str(max_steps),
        "--pool-size",
        str(pool_size),
        "--job-id",
        job_session,
        "--resume",
        "--rl-group-size",
        str(group_size),
        "--rl-epoch",
        str(rl_epoch),
        "--docker-pull-policy",
        docker_pull_policy,
        *(
            ["--agent-start-timeout-s", agent_start_timeout_s]
            if agent_start_timeout_s
            else []
        ),
        *(
            ["--docker-image-archive-dir", docker_image_archive_dir]
            if docker_image_archive_dir
            else []
        ),
        *(["--circuit-breaker-window", str(cb_window)] if cb_window > 0 else []),
        *(
            ["--circuit-breaker-min-samples", str(cb_min_samples)]
            if cb_min_samples > 0
            else []
        ),
        *(
            ["--circuit-breaker-consecutive-timeouts", str(cb_consecutive_timeouts)]
            if cb_consecutive_timeouts > 0
            else []
        ),
        "--gateway-close-timeout-s",
        str(gateway_close_timeout_s),
    ]

    process_env = os.environ.copy()
    if active_evaluation:
        # One trajectory for each fixed task.  Training oversampling must not
        # alter the validation denominator or schedule duplicate tasks.
        process_env["RL_OVERSAMPLE"] = "0"

    cmd.extend(launcher_skip_group_args(skip_group_ids))

    logger.info(f"Starting launcher.py: {' '.join(cmd)}")
    logger.info(
        "Config: group_size=%s, db_url=%s, skip_group_ids=%d",
        group_size,
        db_url,
        len(skip_group_ids),
    )
    logger.info(f"Gateway base URL: {gateway_base_url}")

    try:
        if producer_cancel_event.is_set():
            raise RuntimeError("producer startup cancelled before launcher spawn")
        aievobox_process = subprocess.Popen(
            cmd,
            cwd=aievobox_root,
            env=process_env,
            stdout=None,  # Inherit stdout
            stderr=None,  # Inherit stderr
        )
        logger.info(f"launcher.py started with PID: {aievobox_process.pid}")
        producer_ready = True

        # Record the RL capacity / GPU-ratio config once per rollout start so
        # the timing log is self-describing for offline capacity analysis.
        timing_emit(
            "rl_config",
            mode=get_env("AIEVOBOX_MODE") or "docker",
            pool_size=pool_size,
            group_size=group_size,
            max_steps=max_steps,
            rollout_num_gpus=int(get_env("ROLLOUT_NUM_GPUS") or 0),
            rollout_num_gpus_per_engine=int(
                get_env("ROLLOUT_NUM_GPUS_PER_ENGINE") or 0
            ),
            num_gpus=int(get_env("NUM_GPUS") or 0),
            actor_num_gpus_per_node=int(get_env("ACTOR_NUM_GPUS_PER_NODE") or 0),
            global_batch_size=int(get_env("RL_GLOBAL_BATCH_SIZE") or 0),
            rollout_batch_size=int(get_env("SLIME_ROLLOUT_BATCH_SIZE") or 0),
            num_rollout=int(get_env("NUM_ROLLOUT") or 0),
            rl_epoch=int(get_env("RL_EPOCH") or 0),
            gateway_max_steps=int(get_env("AIEVOBOX_GATEWAY_MAX_STEPS") or -1),
            # Ratio of concurrent env pods to inference GPUs (envs per GPU).
            envs_per_inference_gpu=(
                pool_size / int(get_env("ROLLOUT_NUM_GPUS") or 1)
                if int(get_env("ROLLOUT_NUM_GPUS") or 0) > 0
                else None
            ),
        )
    except Exception as e:
        logger.error(f"Failed to start launcher.py: {e}")
        raise


def _start_aievobox_thread(data: dict) -> None:
    """Thread wrapper that makes startup failures observable to /start_rollout."""
    global producer_starting, producer_start_error, producer_ready
    try:
        start_aievobox_process(data)
    except Exception as exc:
        producer_start_error = repr(exc)
        producer_ready = False
        logger.exception("AIEvoBox producer startup failed")
    finally:
        producer_starting = False
        producer_start_event.set()


async def _start_consumer_only(payload: dict) -> dict:
    """Attach a second policy buffer to the producer policy's shared DB."""
    global group_size, active_batch_size, active_evaluation
    global producer_ready, active_rollout_id

    active_evaluation = bool(payload.get("evaluation", False))
    if active_evaluation:
        raise RuntimeError("dual-policy consumer does not run standalone evaluation")
    group_size = int(
        payload.get("group_size") or payload.get("num_repeat_per_sample", 1)
    )
    active_batch_size = int(payload.get("batch_size") or 0) or None
    active_rollout_id = int(payload.get("rollout_id", -1))
    if active_rollout_id < 0:
        raise RuntimeError("dual-policy consumer requires a non-negative rollout_id")
    db_url = str(
        payload.get("db_url")
        or os.environ.get("AIEVOBOX_DB_URL")
        or f"sqlite:///{AIEVOBOX_ROOT}/rl/rl.db"
    )
    await init_data_manager(
        job_session=str(payload.get("job_session") or _dual_job_session()),
        storage_type=os.environ.get("STORAGE_TYPE", "sqlite"),
        db_url=db_url,
        restart_training=bool(payload.get("restart_training", False)),
    )
    _publish_dual_marker(active_rollout_id, "ready")
    producer_ready = True
    return {
        "message": "Dual-policy consumer attached",
        "ready": True,
        "rollout_id": active_rollout_id,
    }


@app.post("/start_rollout")
async def start_rollout(request: Request):
    global aievobox_process, producer_ready, producer_starting, producer_start_error

    payload = await request.json()

    if _consumer_only():
        if not _dual_policy_enabled():
            raise HTTPException(
                status_code=500,
                detail="consumer-only buffer requires SAFACTORY_DUAL_POLICY_PPO=1",
            )
        try:
            return await _start_consumer_only(payload)
        except Exception as exc:
            producer_ready = False
            logger.exception("Dual-policy consumer startup failed")
            raise HTTPException(status_code=500, detail=repr(exc)) from exc

    try:
        _required_gateway_base_url()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # Serialize lifecycle transitions.  A background startup that has not yet
    # spawned launcher.py must not be mistaken for an idle server.
    with producer_lifecycle_lock:
        if aievobox_process is not None and aievobox_process.poll() is None:
            return {"message": "AIEvoBox is already running", "pid": aievobox_process.pid}
        if producer_starting:
            raise HTTPException(status_code=409, detail="AIEvoBox startup already in progress")
        producer_starting = True
        producer_start_error = None
        producer_start_event.clear()
        producer_cancel_event.clear()

    # Block readers until the background thread has switched DataManager and
    # progress state to this producer's database.
    producer_ready = False
    # Start AIEvoBox in a background thread
    thread = threading.Thread(target=_start_aievobox_thread, args=(payload,), daemon=True)
    thread.start()
    timeout_s = max(1.0, float(os.environ.get("AIEVOBOX_START_ROLLOUT_TIMEOUT_S", "120")))
    ready = await asyncio.to_thread(producer_start_event.wait, timeout_s)
    if not ready:
        producer_cancel_event.set()
        raise HTTPException(status_code=504, detail="AIEvoBox startup timed out")
    if producer_start_error:
        raise HTTPException(status_code=500, detail=producer_start_error)
    return {"message": "Rollout started", "ready": producer_ready}


@app.post("/stop_rollout")
async def stop_rollout():
    """Gracefully stop the AIEvoBox launcher and its active environments.

    Called by slime_generator after collecting enough rollout data,
    before the training step begins. SIGTERM lets launcher.py cancel its
    workers and delete their remote RJobs before the process exits. SIGKILL is
    reserved for a bounded-time fallback when graceful shutdown gets stuck.
    """
    global aievobox_process, producer_ready, producer_starting, active_rollout_id

    if _consumer_only():
        if active_rollout_id is None:
            raise HTTPException(
                status_code=409, detail="dual-policy consumer has no active rollout"
            )
        _publish_dual_marker(active_rollout_id, "sealed")
        producer_ready = False
        return {
            "message": "Dual-policy consumer batch sealed",
            "rollout_id": active_rollout_id,
            "graceful": True,
        }

    if _dual_policy_enabled() and active_rollout_id is not None:
        _publish_dual_marker(active_rollout_id, "sealed")
        peer_policy = str(os.environ.get("SAFACTORY_DUAL_POLICY_PEER_ID") or "").strip()
        await asyncio.to_thread(
            _wait_dual_marker, active_rollout_id, peer_policy, "sealed"
        )
    producer_ready = False
    producer_cancel_event.set()

    if producer_starting:
        timeout_s = max(1.0, float(os.environ.get("AIEVOBOX_START_ROLLOUT_TIMEOUT_S", "120")))
        await asyncio.to_thread(producer_start_event.wait, timeout_s)
        producer_starting = False

    if aievobox_process is None or aievobox_process.poll() is not None:
        logger.info("[stop_rollout] AIEvoBox not running, nothing to stop")
        aievobox_process = None
        return {"message": "AIEvoBox not running"}

    process = aievobox_process
    pid = process.pid
    timeout_s = max(1.0, LAUNCHER_STOP_TIMEOUT_S)
    logger.info(
        "[stop_rollout] Gracefully stopping AIEvoBox launcher "
        f"(pid={pid}, timeout={timeout_s:.1f}s)"
    )

    try:
        graceful = await stop_process_gracefully(process, timeout_s=timeout_s)
        if graceful:
            logger.info(
                "[stop_rollout] AIEvoBox launcher exited gracefully: pid=%s", pid
            )
            return {
                "message": "AIEvoBox stopped",
                "pid": pid,
                "graceful": True,
            }
        logger.warning(
            "[stop_rollout] Graceful shutdown timed out after %.1fs; "
            "force killed launcher pid=%s",
            timeout_s,
            pid,
        )
        return {
            "message": "AIEvoBox force stopped after graceful timeout",
            "pid": pid,
            "graceful": False,
        }
    except Exception:
        logger.exception("[stop_rollout] Error stopping AIEvoBox pid=%s", pid)
        if process.poll() is None:
            try:
                process.kill()
                await asyncio.to_thread(process.wait, timeout=10)
            except Exception:
                logger.exception(
                    "[stop_rollout] Failed to force kill AIEvoBox pid=%s", pid
                )
        return {
            "message": "AIEvoBox stop encountered an error",
            "pid": pid,
            "graceful": False,
        }
    finally:
        if aievobox_process is process:
            aievobox_process = None


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    activity = read_rollout_activity(
        os.environ.get("SAFACTORY_TIMING_LOG")
        or os.path.join(LOG_DIR, "timing.jsonl")
    )
    return {
        "status": "healthy",
        "aievobox_running": (
            producer_ready
            if _consumer_only()
            else aievobox_process is not None and aievobox_process.poll() is None
        ),
        "data_manager_initialized": data_manager is not None,
        "activity_marker": activity.marker,
        "last_activity_at": activity.last_activity_at,
        "activity_event": activity.event,
        "active_episodes": activity.active_episodes,
    }


if __name__ == "__main__":
    port = int(get_env("BUFFER_SERVER_PORT"))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        limit_concurrency=1000,  # Connection concurrency limit
        # limit_max_requests=1000000,  # Maximum request limit
        timeout_keep_alive=5,  # Keep-alive timeout,
    )
