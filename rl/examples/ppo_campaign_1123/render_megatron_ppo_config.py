#!/usr/bin/env python3
"""Render Slime v0.4 actor/critic Megatron role overrides for PPO."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actor-load", required=True)
    parser.add_argument("--actor-save", required=True)
    parser.add_argument("--actor-lr", type=float, required=True)
    parser.add_argument("--critic-load", required=True)
    parser.add_argument("--critic-save", required=True)
    parser.add_argument("--critic-lr", type=float, required=True)
    parser.add_argument("--critic-lr-warmup-iters", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    return parser.parse_args()


def _config(args: argparse.Namespace) -> dict:
    return {
        "megatron": [
            {
                "name": "default",
                "role": "actor",
                "overrides": {
                    "load": args.actor_load,
                    "save": args.actor_save,
                    "lr": args.actor_lr,
                },
            },
            {
                "name": "default",
                "role": "critic",
                "overrides": {
                    "load": args.critic_load,
                    "save": args.critic_save,
                    "lr": args.critic_lr,
                    "lr_warmup_iters": args.critic_lr_warmup_iters,
                },
            },
        ]
    }


def main() -> None:
    args = _parse_args()
    expected = _config(args)
    if args.check:
        actual = yaml.safe_load(args.output.read_text())
        if actual != expected:
            raise SystemExit(f"Megatron PPO role config does not match runtime settings: {args.output}")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    temporary.write_text(yaml.safe_dump(expected, sort_keys=False))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
