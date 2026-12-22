import asyncio
from argparse import Namespace

import pytest
from tests.fast.rollout.test_fully_async_rollout import make_args, make_fn, make_group, train_input
from tests.fast.rollout.test_never_give_up import _answer, _entry, _group, _Requeued, _RetryingDataSource

from miles.rollout.early_exit import (
    CONTINUATION,
    EARLY_EXIT_ROLE_KEY,
    PROBE,
    EarlyExit,
    early_exit_filter,
    probe_continues,
    role,
)
from miles.rollout.resampling import REWARD_BASELINE_KEY, GroupOutcome, make_resampling_policy
from miles.utils.arguments import _validate_early_exit_args
from miles.utils.types import Sample

PROBE_SIZE = 4
GROUP_SIZE = 8  # --n-samples-per-prompt: the continuation


def _args(**overrides) -> Namespace:
    defaults = dict(
        n_samples_per_prompt=GROUP_SIZE,
        early_exit_probe_samples=PROBE_SIZE,
        early_exit_min_probe_pass_rate=None,
        early_exit_max_probe_pass_rate=None,
        early_exit_merge_probe=True,
        async_unused_samples_handler="early_exit",
        reward_key=None,
        max_weight_staleness=None,
        enable_sample_ownership_checker=False,
        use_output_store=False,
    )
    return Namespace(**{**defaults, **overrides})


def _make(**overrides) -> tuple[EarlyExit, _Requeued]:
    requeued = _Requeued()
    requeued.next_index = 100
    policy = EarlyExit(
        _args(**overrides),
        admission_changed=lambda: None,
        reserve_sample_indices=requeued.reserve,
    )
    policy._queue = requeued  # the policy's own queue, so the tests see what it requeues
    return policy, requeued


def _probe(rewards, *, chain_id: int = 7, version: int | None = None) -> list[Sample]:
    group = _group(chain_id, rewards, version=version)
    for sample in group:
        sample.metadata[EARLY_EXIT_ROLE_KEY] = PROBE
    return group


def _offer(policy: EarlyExit, group: list[Sample]):
    """What the buffer does with a finished group: merge, filter, then report the outcome."""
    entry = _entry(group)
    policy.merge_before_filter(entry)
    output = early_exit_filter(policy._args, entry.group)
    policy(entry, GroupOutcome.KEPT if output.keep else GroupOutcome.FILTERED)
    return entry


class TestFilter:
    def test_probes_are_rejected_and_continuations_kept(self):
        assert early_exit_filter(_args(), _probe([0.0, 1.0, 0.0, 0.0])).reason == "early_exit_probe"
        continuation = _group(7, [0.0] * GROUP_SIZE)
        for sample in continuation:
            sample.metadata[EARLY_EXIT_ROLE_KEY] = CONTINUATION
        assert early_exit_filter(_args(), continuation).keep


class TestProbeContinues:
    @pytest.mark.parametrize(
        "low, high, rate, expected",
        [
            (None, None, 0.0, False),
            (None, None, 0.25, True),
            (None, None, 1.0, False),
            (0.5, None, 0.25, False),
            (0.5, None, 0.5, True),
            (None, 0.5, 0.75, False),
            (0.0, 1.0, 0.0, True),
            (0.0, 1.0, 1.0, True),
        ],
    )
    def test_bounds_are_inclusive_and_unset_ones_exclude_zero_and_one(self, low, high, rate, expected):
        args = _args(early_exit_min_probe_pass_rate=low, early_exit_max_probe_pass_rate=high)
        assert probe_continues(args, rate) == expected


class TestNewGroups:
    def test_a_smaller_probe_takes_the_first_samples(self):
        policy, _ = _make()
        probe = policy.next_group(lambda: _group(7, [0.0] * GROUP_SIZE))
        assert [sample.index for sample in probe] == [0, 1, 2, 3]
        assert role(probe) == PROBE

    def test_a_requeued_continuation_goes_out_whole_before_new_prompts(self):
        policy, _ = _make()
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        continuation = policy.next_group(lambda: _group(8, [0.0] * GROUP_SIZE))
        assert len(continuation) == GROUP_SIZE and role(continuation) == CONTINUATION
        assert len(policy.next_group(lambda: _group(8, [0.0] * GROUP_SIZE))) == PROBE_SIZE

    def test_a_larger_probe_gets_fresh_indices_on_the_same_chain(self):
        policy, _ = _make(early_exit_probe_samples=10)
        probe = policy.next_group(lambda: _group(7, [0.0] * GROUP_SIZE))
        assert [sample.index for sample in probe] == [*range(8), 100, 101]
        assert {sample.group_index for sample in probe} == {7}
        assert all(sample.metadata[EARLY_EXIT_ROLE_KEY] == PROBE for sample in probe)


class TestEarlyExit:
    @pytest.mark.parametrize("reward, metric", [(0.0, "exits_below_min"), (1.0, "exits_above_max")])
    def test_a_probe_with_every_sample_alike_exits(self, reward, metric):
        policy, requeued = _make()
        _offer(policy, _probe([reward] * PROBE_SIZE))
        assert requeued == [] and policy._pending == {}
        metrics = policy.collect_metrics()
        assert metrics[f"rollout/early_exit/{metric}"] == 1
        assert metrics["rollout/early_exit/continued_fraction"] == 0

    def test_a_probe_below_the_minimum_pass_rate_exits(self):
        policy, requeued = _make(early_exit_min_probe_pass_rate=0.5)
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        assert requeued == []

    def test_a_continued_probe_merges_with_its_continuation_and_stamps_the_baseline(self):
        policy, requeued = _make()
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        [continuation] = requeued
        assert len(continuation) == GROUP_SIZE and role(continuation) == CONTINUATION
        assert {sample.group_index for sample in continuation} == {7}

        entry = _offer(policy, _answer(continuation, [1.0] * 4 + [0.0] * 4))
        assert len(entry.group) == PROBE_SIZE + GROUP_SIZE
        assert entry.group[0].metadata[REWARD_BASELINE_KEY] == {"sum": 5.0, "sq_sum": 5.0, "count": 12}
        policy.check_trained_group(entry.group, n_samples_per_prompt=GROUP_SIZE)
        assert policy._pending == {}
        assert policy.rollout_metrics([entry.group])["rollout/early_exit/merged_probe_fraction"] == 1.0

    def test_without_merging_the_continuation_trains_alone(self):
        policy, requeued = _make(early_exit_merge_probe=False)
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        assert policy._pending == {}
        entry = _offer(policy, _answer(requeued[0], [0.0] * GROUP_SIZE))
        assert len(entry.group) == GROUP_SIZE
        assert REWARD_BASELINE_KEY not in entry.group[0].metadata
        policy.check_trained_group(entry.group, n_samples_per_prompt=GROUP_SIZE)
        with pytest.raises(AssertionError):
            policy.check_trained_group(entry.group + entry.group[:PROBE_SIZE], n_samples_per_prompt=GROUP_SIZE)

    def test_a_probe_too_stale_to_merge_stays_in_the_baseline(self):
        policy, requeued = _make(max_weight_staleness=2)
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0], version=0))
        entry = _offer(policy, _answer(requeued[0], [0.0] * GROUP_SIZE, version=5))
        assert len(entry.group) == GROUP_SIZE
        assert entry.group[0].metadata[REWARD_BASELINE_KEY]["count"] == PROBE_SIZE + GROUP_SIZE

    def test_prune_stale_drops_only_the_probe(self):
        policy, requeued = _make(max_weight_staleness=2)
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0], version=1))
        entry = _offer(policy, _answer(requeued[0], [0.0] * GROUP_SIZE, version=3))
        policy.prune_stale(entry, current_version=3)
        assert len(entry.group) == PROBE_SIZE + GROUP_SIZE
        policy.prune_stale(entry, current_version=4)
        assert len(entry.group) == GROUP_SIZE and role(entry.group) == CONTINUATION

    def test_a_stale_continuation_is_regenerated_and_its_probe_waits_again(self):
        policy, requeued = _make()
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        entry = _offer(policy, _answer(requeued[0], [1.0] * GROUP_SIZE))
        policy(entry, GroupOutcome.STALE)

        retry = requeued[-1]
        assert len(retry) == GROUP_SIZE and role(retry) == CONTINUATION
        pending = policy._pending[7]
        assert (pending.reward_sum, pending.sample_count, len(pending.samples)) == (1.0, PROBE_SIZE, PROBE_SIZE)
        merged = _offer(policy, _answer(retry, [0.0] * GROUP_SIZE))
        assert merged.group[0].metadata[REWARD_BASELINE_KEY] == {"sum": 1.0, "sq_sum": 1.0, "count": 12}

    @pytest.mark.parametrize("outcome", [GroupOutcome.ABORTED, GroupOutcome.RESTORED])
    def test_a_lost_probe_is_probed_again(self, outcome):
        policy, requeued = _make()
        policy(_entry(_probe([0.0] * PROBE_SIZE)), outcome)
        [retry] = requeued
        assert len(retry) == PROBE_SIZE and role(retry) == PROBE

    @pytest.mark.parametrize("outcome", [GroupOutcome.ABORTED, GroupOutcome.MISSING_REWARD])
    def test_a_lost_continuation_is_regenerated(self, outcome):
        policy, requeued = _make()
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        policy(_entry(requeued[0]), outcome)
        assert len(requeued) == 2 and role(requeued[1]) == CONTINUATION
        assert 7 in policy._pending

    def test_pending_probes_survive_a_checkpoint_round_trip(self):
        policy, _ = _make()
        _offer(policy, _probe([1.0, 0.0, 0.0, 0.0]))
        restored, _ = _make()
        restored.load_state_dict(policy.state_dict())
        assert restored._pending.keys() == {7}

    def test_the_factory_builds_early_exit(self):
        policy = make_resampling_policy(
            _args(),
            data_source=_RetryingDataSource([]),
            admission_changed=lambda: None,
        )
        assert isinstance(policy, EarlyExit)


class TestFullyAsyncRolloutWithEarlyExit:
    async def test_a_probe_with_signal_trains_merged_with_its_continuation(self, monkeypatch):
        """The probe is one sample of a two-sample prompt group; it passes, so two more are generated."""
        args = make_args(
            rollout_batch_size=1,
            async_unused_samples_handler="early_exit",
            dynamic_sampling_filter_path="miles.rollout.early_exit.early_exit_filter",
            early_exit_probe_samples=1,
            early_exit_min_probe_pass_rate=1.0,
            early_exit_max_probe_pass_rate=1.0,
            early_exit_merge_probe=True,
            ngu_reward_rescaling=True,
            async_max_concurrent_samples=2,
        )
        sizes = []

        async def generate(state, group, sampling_params, evaluation=False, sample_done_callback=None):
            await asyncio.sleep(0)
            sizes.append(len(group))
            for sample in group:
                sample.status, sample.reward = Sample.Status.COMPLETED, 1.0
            return group

        fn = make_fn(monkeypatch, args, _RetryingDataSource([make_group(1, reward=0)]), generate=generate)
        output = await asyncio.wait_for(fn(train_input(rollout_id=0)), timeout=5)
        await fn.dispose()

        assert sizes[:2] == [1, 2]
        [group] = output.samples
        assert [sample.index for sample in group] == [10, 10_000, 10_001]
        assert [sample.metadata[EARLY_EXIT_ROLE_KEY] for sample in group] == [PROBE, CONTINUATION, CONTINUATION]
        assert output.metrics["rollout/early_exit/merged_probe_fraction"] == 1.0


class TestValidateEarlyExitArgs:
    @staticmethod
    def _args(**overrides) -> Namespace:
        defaults = dict(
            async_unused_samples_handler="early_exit",
            early_exit_probe_samples=4,
            early_exit_min_probe_pass_rate=None,
            early_exit_max_probe_pass_rate=None,
            early_exit_merge_probe=True,
            dynamic_sampling_filter_path="miles.rollout.early_exit.early_exit_filter",
            fully_async=True,
            partial_rollout=False,
            rollout_submission_granularity=None,
            use_dynamic_global_batch_size=True,
            custom_async_data_buffer_path=None,
            use_output_store=False,
            enable_sample_ownership_checker=False,
        )
        return Namespace(**{**defaults, **overrides})

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(),
            dict(early_exit_min_probe_pass_rate=0.25, early_exit_max_probe_pass_rate=0.75),
            dict(early_exit_merge_probe=False, use_dynamic_global_batch_size=False),
        ],
    )
    def test_supported_setups_pass(self, overrides):
        _validate_early_exit_args(self._args(**overrides))

    def test_other_handlers_skip_every_other_check(self):
        _validate_early_exit_args(self._args(async_unused_samples_handler="drop", dynamic_sampling_filter_path=None))

    @pytest.mark.parametrize(
        "overrides", [dict(early_exit_min_probe_pass_rate=0.5), dict(early_exit_merge_probe=False)]
    )
    def test_early_exit_flags_without_the_handler_are_rejected(self, overrides):
        with pytest.raises(AssertionError, match="--early-exit-"):
            _validate_early_exit_args(self._args(async_unused_samples_handler="drop", **overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(early_exit_probe_samples=0),
            dict(early_exit_min_probe_pass_rate=1.5),
            dict(early_exit_min_probe_pass_rate=0.75, early_exit_max_probe_pass_rate=0.25),
            dict(
                dynamic_sampling_filter_path="miles.rollout.filter_hub.common_filters.apply_reward_nonzero_std_filter"
            ),
            dict(fully_async=False),
            dict(custom_async_data_buffer_path="my.Buffer"),
            dict(partial_rollout=True),
            dict(rollout_submission_granularity="sample"),
            dict(use_dynamic_global_batch_size=False),
            dict(use_output_store=True),
            dict(enable_sample_ownership_checker=True),
        ],
    )
    def test_unsupported_setups_are_rejected(self, overrides):
        with pytest.raises(AssertionError):
            _validate_early_exit_args(self._args(**overrides))
