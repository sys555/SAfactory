#!/usr/bin/env python3
"""Build a standalone HTML dashboard for PatchEval RL efficiency analysis.

Reads:
  - <log_dir>/timing.jsonl   (llm_step / episode / eval / active_envs / rl_config)
  - <log_dir>/slime.log       (Timer <phase> start/end + Meta info lines)

Writes a self-contained dark-theme HTML dashboard (no external deps).

Usage:
  python build_rl_efficiency_dashboard.py \
    --log-dir /path/to/logs/patcheval_qwen3_8_27b/20260907-133737 \
    --output  /path/to/rl_efficiency_dashboard.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import rl_efficiency_data as data_mod

SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = SCRIPT_DIR / "rl_efficiency_template.html"
JS_PATH = SCRIPT_DIR / "rl_efficiency_js.txt"


def build_html(log_dir: Path, title: str) -> str:
    data = data_mod.collect(log_dir)
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    js = JS_PATH.read_text(encoding="utf-8")
    # inject data into JS
    js_with_data = js.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    # inject JS into template
    html = template.replace("<!--JS_HERE-->", js_with_data)
    html = html.replace("__TITLE__", title)
    html = html.replace("__LOGDIR__", data.get("logDir", str(log_dir)))
    return html


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("/mnt/shared-storage-user/leishanzhe/repo/SAfactory/logs/patcheval_qwen3_8_27b/20260907-133737"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/mnt/shared-storage-user/leishanzhe/repo/SAfactory/rl/examples/patcheval/rl_efficiency_dashboard.html"),
    )
    parser.add_argument("--title", default="PatchEval RL 效率分析 — Qwen3.8-27B")
    args = parser.parse_args()

    html = build_html(args.log_dir, args.title)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote dashboard: {args.output} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
