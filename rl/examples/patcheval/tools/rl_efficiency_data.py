#!/usr/bin/env python3
"""Data extraction for PatchEval RL efficiency analysis."""
from __future__ import annotations

import ast
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

STEP_PHASES = ["train_wait", "update_weights", "data_preprocess", "log_probs", "actor_train"]
PHASE_LABEL = {
    "train_wait": "Rollout 采样",
    "update_weights": "权重更新",
    "data_preprocess": "数据预处理",
    "log_probs": "LogProb 计算",
    "actor_train": "Actor 训练",
}
PHASE_COLOR = {
    "train_wait": "#79a7ff",
    "update_weights": "#f0a35e",
    "data_preprocess": "#aab2c0",
    "log_probs": "#c792ea",
    "actor_train": "#83c66d",
}


def as_float(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def safe_mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else 0.0


def safe_median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else 0.0


def parse_timer_events(log_path: Path):
    timer_re = re.compile(
        r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] timer\.py:\d+ - Timer (\w+) (start|end)"
        r"(?: \(elapsed: ([\d.]+)s\))?"
    )
    open_timers = {}
    events = []
    with log_path.open(errors="replace") as f:
        for line in f:
            m = timer_re.search(line)
            if not m:
                continue
            ts_str, name, kind, elapsed = m.groups()
            ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            if kind == "start":
                open_timers[name] = ts
            else:
                if name in open_timers:
                    start = open_timers.pop(name)
                    el = float(elapsed) if elapsed else (ts - start).total_seconds()
                    events.append({"phase": name, "start_ts": start.strftime("%H:%M:%S"), "elapsed": el})
    events.sort(key=lambda e: e["start_ts"])
    return events


def group_steps(timer_events):
    """Group timer events into RL steps. Each step starts at a train_wait."""
    steps = []
    cur = None
    for e in timer_events:
        ph = e["phase"]
        if ph == "train_wait":
            if cur is not None:
                steps.append(cur)
            cur = {"train_wait": e["elapsed"]}
        elif cur is not None:
            if ph == "train":
                cur["train_total"] = e["elapsed"]
            else:
                cur[ph] = e["elapsed"]
    if cur is not None:
        steps.append(cur)
    return steps


def parse_meta_infos(log_path: Path):
    meta_re = re.compile(r"Meta info: (\{.*?\})")
    metas = []
    with log_path.open(errors="replace") as f:
        for line in f:
            m = meta_re.search(line)
            if m:
                try:
                    metas.append(ast.literal_eval(m.group(1)))
                except Exception:
                    pass
    return metas


def parse_timing_jsonl(path: Path):
    llm_steps, episodes, evals, active_envs, configs = [], [], [], [], []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = d.get("event")
            if ev == "llm_step":
                llm_steps.append(d)
            elif ev == "episode":
                episodes.append(d)
            elif ev == "eval":
                evals.append(d)
            elif ev == "active_envs":
                active_envs.append(d)
            elif ev == "rl_config":
                configs.append(d)
    return {
        "llm_steps": llm_steps,
        "episodes": episodes,
        "evals": evals,
        "active_envs": active_envs,
        "configs": configs,
    }


def histogram(values, edges, labels):
    hist = [0] * len(labels)
    for x in values:
        for i, edge in enumerate(edges):
            if x <= edge:
                hist[i] += 1
                break
    return [{"label": labels[i], "count": hist[i]} for i in range(len(labels))]


def collect(log_dir: Path):
    timing = parse_timing_jsonl(log_dir / "timing.jsonl")
    timer_events = parse_timer_events(log_dir / "slime.log")
    steps = group_steps(timer_events)
    metas = parse_meta_infos(log_dir / "slime.log")

    # build step rows with totals
    step_rows = []
    for i, st in enumerate(steps, 1):
        row = {"step": i}
        for ph in STEP_PHASES:
            row[ph] = st.get(ph)
        row["train_total"] = st.get("train_total")
        tw = row.get("train_wait") or 0.0
        uw = row.get("update_weights") or 0.0
        tt = row.get("train_total") or 0.0
        row["step_total"] = round(tw + uw + tt, 1)
        step_rows.append(row)

    llm = timing["llm_steps"]
    eps = timing["episodes"]
    evs = timing["evals"]
    ae = timing["active_envs"]

    ep_elapsed = [as_float(e.get("episode_elapsed_s")) for e in eps]
    ep_elapsed = [x for x in ep_elapsed if x is not None]
    lat = [as_float(s.get("latency_ms")) for s in llm]
    lat = [x for x in lat if x is not None]
    pt = [as_float(s.get("prompt_tokens")) for s in llm]
    pt = [x for x in pt if x is not None]
    ct = [as_float(s.get("completion_tokens")) for s in llm]
    ct = [x for x in ct if x is not None]
    ttft = [as_float(s.get("ttft_ms")) for s in llm]
    ttft = [x for x in ttft if x is not None]

    success_count = sum(1 for e in evs if e.get("strict_success"))
    vt = Counter(e.get("validation_type") for e in evs)

    reward_by_ver = defaultdict(list)
    for m in metas:
        v = m.get("avg_weight_version")
        r = m.get("avg_reward")
        if v is not None and r is not None:
            reward_by_ver[v].append(r)
    reward_curve = [
        {"ver": v, "reward": round(statistics.mean(rs), 3)}
        for v, rs in sorted(reward_by_ver.items())
    ]

    # active envs downsample
    if ae:
        n = len(ae)
        stride = max(1, n // 400)
        ae_curve = [
            {"t": ae[i]["ts"], "v": ae[i].get("active_episodes", 0)}
            for i in range(0, n, stride)
        ]
        ae_curve.append({"t": ae[-1]["ts"], "v": ae[-1].get("active_episodes", 0)})
    else:
        ae_curve = []

    ep_hist = histogram(
        ep_elapsed,
        [60, 120, 240, 360, 480, 600, 900, 1200, 1e9],
        ["<1m", "1-2m", "2-4m", "4-6m", "6-8m", "8-10m", "10-15m", "15-20m", ">20m"],
    )
    lat_hist = histogram(
        lat,
        [1000, 3000, 10000, 30000, 60000, 120000, 300000, 1e12],
        ["<1s", "1-3s", "3-10s", "10-30s", "30-60s", "60-120s", "120-300s", ">300s"],
    )

    # tokens over time (downsample)
    if llm:
        n = len(llm)
        stride = max(1, n // 400)
        tok_curve = [
            {
                "i": j,
                "pt": as_float(llm[j].get("prompt_tokens")) or 0,
                "ct": as_float(llm[j].get("completion_tokens")) or 0,
            }
            for j in range(0, n, stride)
        ]
    else:
        tok_curve = []

    total_steps = len(step_rows)
    total_wall = sum(r["step_total"] or 0 for r in step_rows)
    rollout_total = sum((r.get("train_wait") or 0) for r in step_rows)
    train_total = sum((r.get("train_total") or 0) for r in step_rows)
    logp_total = sum((r.get("log_probs") or 0) for r in step_rows)
    actor_total = sum((r.get("actor_train") or 0) for r in step_rows)
    uw_total = sum((r.get("update_weights") or 0) for r in step_rows)

    return {
        "config": timing["configs"][0] if timing["configs"] else {},
        "logDir": str(log_dir),
        "summary": {
            "totalSteps": total_steps,
            "totalWallH": round(total_wall / 3600, 2),
            "rolloutH": round(rollout_total / 3600, 2),
            "trainH": round(train_total / 3600, 2),
            "logpH": round(logp_total / 3600, 2),
            "actorH": round(actor_total / 3600, 2),
            "uwH": round(uw_total / 3600, 2),
            "rolloutPct": round(rollout_total / total_wall * 100, 1) if total_wall else 0,
            "trainPct": round(train_total / total_wall * 100, 1) if total_wall else 0,
            "avgStepMin": round(total_wall / total_steps / 60, 1) if total_steps else 0,
            "episodes": len(eps),
            "llmSteps": len(llm),
            "evals": len(evs),
            "successCount": success_count,
            "successRate": round(success_count / len(evs) * 100, 1) if evs else 0,
            "epMeanMin": round(safe_mean(ep_elapsed) / 60, 1),
            "epMedianMin": round(safe_median(ep_elapsed) / 60, 1),
            "epMaxMin": round(max(ep_elapsed) / 60, 1) if ep_elapsed else 0,
            "latMeanS": round(safe_mean(lat) / 1000, 2),
            "latMedianS": round(safe_median(lat) / 1000, 2),
            "latMaxS": round(max(lat) / 1000, 1) if lat else 0,
            "ttftMeanS": round(safe_mean(ttft) / 1000, 2) if ttft else 0,
            "promptTokTotal": sum(pt),
            "completionTokTotal": sum(ct),
            "tokPerSec": round(sum(ct) / total_wall, 1) if total_wall else 0,
        },
        "stepRows": step_rows,
        "rewardCurve": reward_curve,
        "aeCurve": ae_curve,
        "epHist": ep_hist,
        "latHist": lat_hist,
        "tokCurve": tok_curve,
        "validationTypes": dict(vt),
    }
