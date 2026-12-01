from __future__ import annotations

import math
from typing import Any


def scale_verifier_reward_for_ppo(
    args: Any, samples: list[Any]
) -> tuple[list[float], list[float]]:
    """Convert SAfactory's normalized [0, 10] verifier score to PPO [0, 1]."""
    raw_rewards = [float(sample.get_reward_value(args)) for sample in samples]
    for reward in raw_rewards:
        if not math.isfinite(reward) or not 0.0 <= reward <= 10.0:
            raise ValueError(
                f"PatchEval PPO expects finite verifier rewards in [0, 10], got {reward}"
            )
    return raw_rewards, [reward / 10.0 for reward in raw_rewards]
