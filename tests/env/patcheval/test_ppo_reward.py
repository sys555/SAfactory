from __future__ import annotations

import pytest

from rl.examples.patcheval.ppo_reward import scale_verifier_reward_for_ppo


class Sample:
    def __init__(self, reward: float):
        self.reward = reward

    def get_reward_value(self, _args):
        return self.reward


def test_reward_scaling():
    raw, rewards = scale_verifier_reward_for_ppo(None, [Sample(0), Sample(5), Sample(10)])
    assert raw == [0.0, 5.0, 10.0]
    assert rewards == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("reward", [-1, 10.1, float("nan")])
def test_reward_scaling_rejects_invalid_values(reward):
    with pytest.raises(ValueError):
        scale_verifier_reward_for_ppo(None, [Sample(reward)])
