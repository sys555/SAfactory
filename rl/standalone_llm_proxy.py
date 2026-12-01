#!/usr/bin/env python3
"""Run the training LLM proxy without starting a Slime learner."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import uvicorn
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase, ProcessorMixin


RL_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("AIEVOBOX_ROOT", "/tmp/safactory-standalone-llm-proxy")
Path(os.environ["AIEVOBOX_ROOT"]).joinpath("logs").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RL_ROOT))
sys.path.insert(0, str(RL_ROOT / "mask"))
slime_root = Path(os.environ.get("SLIME_HOME", "/root/slime"))
if slime_root.is_dir():
    sys.path.insert(0, str(slime_root))

import llm_proxy  # noqa: E402
from chat_template_adapter import create_adapter  # noqa: E402
from trajectory_mask_builder import TrajectoryMaskBuilder  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--remote-engine-url", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--adapter", default="qwen3_5")
    parser.add_argument("--max-length", type=int, default=65536)
    parser.add_argument("--max-response-length", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    processor = None
    try:
        candidate = AutoProcessor.from_pretrained(
            args.model_path, trust_remote_code=True, local_files_only=True
        )
        if not isinstance(candidate, PreTrainedTokenizerBase) and isinstance(
            candidate, ProcessorMixin
        ):
            processor = candidate
    except Exception:
        pass

    adapter = create_adapter(args.adapter, tokenizer, processor)
    state = llm_proxy.STATE
    state.tokenizer = tokenizer
    state.processor = processor
    state.chat_template_adapter = adapter
    state.trajectory_mask_builder = TrajectoryMaskBuilder(
        tokenizer, processor, adapter=adapter
    )
    state.remote_engine_url = args.remote_engine_url.rstrip("/")
    state.max_length = args.max_length
    state.max_response_length = args.max_response_length
    state.temperature = args.temperature
    state.top_p = args.top_p

    uvicorn.run(
        llm_proxy.app,
        host=args.host,
        port=args.port,
        timeout_keep_alive=5,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
