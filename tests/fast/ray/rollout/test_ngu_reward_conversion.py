"""Chain-baseline regression coverage without a Ray cluster fixture."""

import pytest
from tests.fast.ray.rollout.conftest import make_args, make_samples_grouped

from miles.ray.rollout.train_data_conversion import _post_process_rewards
from miles.rollout.resampling import REWARD_BASELINE_KEY


class TestNeverGiveUpRewards:
    @staticmethod
    def _never_give_up(rewards, *, grpo_std_normalization, chain=None, response_lengths=None, **overrides):
        """Advantages of one merged NGU group whose chain has (reward sum, sum of squares, count); with no
        ``chain``, of the same group trained as plain GRPO."""
        args = make_args(
            advantage_estimator="grpo",
            rewards_normalization=True,
            grpo_std_normalization=grpo_std_normalization,
            **overrides,
        )
        samples = make_samples_grouped(1, len(rewards), rewards=rewards)
        for sample, length in zip(samples, response_lengths or [], strict=False):
            sample.response_length, sample.loss_mask = length, [1] * length
        for sample in samples if chain is not None else []:
            sample.metadata[REWARD_BASELINE_KEY] = {"sum": chain[0], "sq_sum": chain[1], "count": chain[2]}
        return _post_process_rewards(args, samples, custom_reward_post_process_func=None)[1]

    @pytest.mark.parametrize(
        "grpo_std_normalization, expected",
        [(True, [2.475, -0.825, -0.825, -0.825]), (False, [0.875, -0.2917, -0.2917, -0.2917])],
    )
    def test_never_give_up_binary_group_trains_against_its_stale_attempt(self, grpo_std_normalization, expected):
        """Stale [0, 0, 0, 0] plus trained [1, 0, 0, 0]: the chain has sum 1, sum of squares 1, 8 samples."""
        processed = self._never_give_up(
            [1.0, 0.0, 0.0, 0.0], grpo_std_normalization=grpo_std_normalization, chain=(1.0, 1.0, 8)
        )
        assert processed == pytest.approx(expected, abs=1e-3)

    def test_never_give_up_partial_rewards_train_against_their_stale_attempt(self):
        """Stale [0.2] * 4 plus trained [1, 0.6, 0.2, 0]: the chain has sum 2.6, sum of squares 1.56, 8 samples."""
        processed = self._never_give_up([1.0, 0.6, 0.2, 0.0], grpo_std_normalization=True, chain=(2.6, 1.56, 8))
        assert processed == pytest.approx([2.112, 0.339, -0.913, -1.538], abs=1e-3)

    @pytest.mark.parametrize("grpo_std_normalization", [True, False])
    def test_never_give_up_group_without_stale_attempts_matches_plain_grpo(self, grpo_std_normalization):
        rewards = [1.0, 0.0, 0.0, 0.0]
        processed = self._never_give_up(rewards, grpo_std_normalization=grpo_std_normalization, chain=(1.0, 1.0, 4))
        args = make_args(
            advantage_estimator="grpo", rewards_normalization=True, grpo_std_normalization=grpo_std_normalization
        )
        plain = _post_process_rewards(
            args, make_samples_grouped(1, 4, rewards=rewards), custom_reward_post_process_func=None
        )[1]
        assert processed == pytest.approx(plain, abs=1e-5)

    @pytest.mark.parametrize("grpo_std_normalization", [True, False])
    def test_length_penalty_without_stale_attempts_matches_plain_grpo(self, grpo_std_normalization):
        """The penalty shapes the second correct answer to 0.5, which is neither a chain effect nor a wrong answer."""
        setup = dict(
            rewards=[1.0, 1.0, 0.0, 0.0],
            grpo_std_normalization=grpo_std_normalization,
            response_lengths=[10, 20, 10, 10],
            length_penalty_coeff=1.0,
        )
        plain = self._never_give_up(**setup)

        assert plain[1] < plain[0]
        assert self._never_give_up(**setup, chain=(2.0, 2.0, 4)) == pytest.approx(plain, abs=1e-5)

    def test_length_penalty_with_a_stale_attempt_shifts_only_the_wrong_answers(self):
        """Stale [0] * 4 plus trained [1, 0.5, 0, 0] after the penalty: b = 1.5 / 8, so the wrong answers move
        by (4b - 1.5) / 2 = -0.375 and the correct ones keep their 0.5 gap."""
        processed = self._never_give_up(
            [1.0, 1.0, 0.0, 0.0],
            grpo_std_normalization=False,
            chain=(2.0, 2.0, 8),
            response_lengths=[10, 20, 10, 10],
            length_penalty_coeff=1.0,
        )
        assert processed == pytest.approx([0.8125, 0.3125, -0.5625, -0.5625], abs=1e-5)

    @pytest.mark.parametrize("grpo_std_normalization", [True, False])
    def test_disabled_rescaling_ignores_the_stale_attempt(self, grpo_std_normalization):
        rewards = [1.0, 0.0, 0.0, 0.0]
        processed = self._never_give_up(
            rewards, grpo_std_normalization=grpo_std_normalization, chain=(1.0, 1.0, 8), ngu_reward_rescaling=False
        )
        assert processed == self._never_give_up(rewards, grpo_std_normalization=grpo_std_normalization)
