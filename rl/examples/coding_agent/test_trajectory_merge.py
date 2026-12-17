from dataclasses import dataclass, field
import unittest

from trajectory_merge import merge_trajectory_samples


@dataclass
class FakeSample:
    tokens: list[int]
    response_length: int
    loss_mask: list[int]
    rollout_log_probs: list[float]
    reward: float = 1.0
    metadata: dict = field(default_factory=dict)
    remove_sample: bool = False
    non_generation_time: float = 0.0


class TrajectoryMergeTests(unittest.TestCase):
    def test_merges_turns_into_one_masked_trajectory(self):
        first = FakeSample(
            tokens=[10, 11, 20, 21],
            response_length=2,
            loss_mask=[1, 1],
            rollout_log_probs=[-0.2, -0.3],
        )
        final = FakeSample(
            tokens=[10, 11, 20, 21, 30, 40, 41],
            response_length=2,
            loss_mask=[1, 1],
            rollout_log_probs=[-0.4, -0.5],
        )

        merged = merge_trajectory_samples([first, final])

        self.assertEqual(merged.tokens, final.tokens)
        self.assertEqual(merged.response_length, 5)
        self.assertEqual(merged.loss_mask, [1, 1, 0, 1, 1])
        self.assertEqual(merged.rollout_log_probs, [-0.2, -0.3, 0.0, -0.4, -0.5])
        self.assertEqual(merged.metadata["trajectory_merge"]["source_samples"], 2)

    def test_projects_exact_turn_tokens_across_retokenization_drift(self):
        first = FakeSample(
            tokens=[10, 11, 20, 21],
            response_length=2,
            loss_mask=[1, 1],
            rollout_log_probs=[-0.2, -0.3],
        )
        final = FakeSample(
            tokens=[10, 11, 99, 20, 21, 30, 40],
            response_length=1,
            loss_mask=[1],
            rollout_log_probs=[-0.4],
        )

        merged = merge_trajectory_samples([first, final])

        self.assertEqual(merged.loss_mask, [0, 1, 1, 0, 1])
        self.assertEqual(merged.metadata["trajectory_merge"]["matched_train_tokens"], 3)
        self.assertEqual(merged.metadata["trajectory_merge"]["unmatched_train_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
