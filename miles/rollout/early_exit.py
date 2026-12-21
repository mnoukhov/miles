"""Early exit: probe a prompt with a few samples, and spend the full group only where the probe looks useful.

Selected with ``--async-unused-samples-handler early_exit`` under ``--fully-async``, together with
``--dynamic-sampling-filter-path miles.rollout.early_exit.early_exit_filter``. Each new prompt is first
*probed* with ``--early-exit-probe-samples`` samples, and its pass rate (the fraction with a correct
reward, see :func:`~miles.rollout.reward_shaping.is_correct_reward`) decides what happens next:

- outside ``[--early-exit-min-probe-pass-rate, --early-exit-max-probe-pass-rate]``: the prompt exits
  early and is dropped. By default a probe exits when every sample is wrong or every sample is right;
- inside: the prompt is requeued once for a *continuation* of ``--n-samples-per-prompt`` samples. The
  continuation always passes the filter and trains.

With ``--early-exit-merge-probe`` (the default) the probe trains too, merged with its continuation as one
group of probe + continuation samples, so the group sizes vary and ``--use-dynamic-global-batch-size`` is
required. A probe more than ``--max-weight-staleness`` versions old when the group trains is pruned, but
its rewards stay in the group's GRPO baseline (see ``--ngu-reward-rescaling``). With
``--no-early-exit-merge-probe`` the probe only decides, and the continuation trains on its own.

A probe or continuation lost to an abort is regenerated, and so is a stale continuation; the probe of a
stale merged group is kept for the next continuation.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from miles.rollout.filter_hub.base_types import FilterOutput, iter_samples
from miles.rollout.filter_hub.common_filters import group_staleness, group_weight_version_stats
from miles.rollout.fully_async_data_buffer import DataBufferInput
from miles.rollout.never_give_up import make_retry_group
from miles.rollout.resampling import FAILED_OUTCOMES, REWARD_BASELINE_KEY, GroupOutcome, NoResampling
from miles.rollout.reward_shaping import is_correct_reward
from miles.utils.types import Sample

EARLY_EXIT_ROLE_KEY = "early_exit_role"
PROBE = "probe"
CONTINUATION = "continuation"


def role(group) -> str:
    """A group's role, read from its last sample: a merged group puts its probe in front of the continuation."""
    *_, last = iter_samples(group)
    return _role(last)


def early_exit_filter(args, samples, **kwargs) -> FilterOutput:
    """Keep every continuation and reject every probe; :class:`EarlyExit` decides whether a probe continues."""
    if role(samples) == CONTINUATION:
        return FilterOutput(keep=True)
    return FilterOutput(keep=False, reason="early_exit_probe")


def probe_continues(args, pass_rate: float) -> bool:
    """Whether a probe with ``pass_rate`` gets a continuation. An unset bound excludes 0 (minimum) or 1 (maximum)."""
    low, high = args.early_exit_min_probe_pass_rate, args.early_exit_max_probe_pass_rate
    above = pass_rate > 0 if low is None else pass_rate >= low
    below = pass_rate < 1 if high is None else pass_rate <= high
    return above and below


@dataclass
class PendingProbe:
    """A probe waiting for its continuation. ``samples`` are the ones still fresh enough to merge; the
    reward totals count every probe sample, for the baseline."""

    retry_template: Sample
    samples: list[Sample] = field(default_factory=list)
    reward_sum: float = 0.0
    reward_sq_sum: float = 0.0
    sample_count: int = 0


class EarlyExit(NoResampling):
    """The ``early_exit`` resampling policy (see the module docstring).

    ``reserve_sample_indices`` hands out fresh ``Sample.index`` values for continuations and
    regenerated probes. With
    ``--early-exit-merge-probe``, probes waiting for their continuation live here, so one instance
    outlives a single rollout and is checkpointed with the rollout function.
    """

    def __init__(
        self,
        args,
        *,
        admission_changed: Callable[[], None],
        reserve_sample_indices: Callable[[int], list[int]],
    ):
        super().__init__(args, admission_changed=admission_changed)
        self._reserve_sample_indices = reserve_sample_indices
        self._merge = args.early_exit_merge_probe
        self._probe_size = args.early_exit_probe_samples
        self._pending: dict[int, PendingProbe] = {}
        self._metrics = Counter()

    # --------------------------- resampling policy ---------------------------

    def next_group(self, draw_new: Callable[[], list[Sample]]) -> list[Sample]:
        """A requeued group as it is, or else a new prompt cut to a probe."""
        return super().next_group(lambda: self._probe_from(draw_new()))

    def _probe_from(self, prompt_group: list[Sample]) -> list[Sample]:
        """Turn a new prompt's ``n_samples_per_prompt`` samples into a probe of ``--early-exit-probe-samples``."""
        if self._probe_size <= len(prompt_group):
            probe = prompt_group[: self._probe_size]
        else:
            extra = self._reserve_sample_indices(self._probe_size - len(prompt_group))
            probe = prompt_group + make_retry_group(prompt_group[0], sample_indices=extra)
        for sample in probe:
            sample.metadata[EARLY_EXIT_ROLE_KEY] = PROBE
        return probe

    def __call__(self, entry: DataBufferInput, outcome: GroupOutcome) -> None:
        super().__call__(entry, outcome)  # drop and record failed rounds
        group = entry.group
        if outcome == GroupOutcome.FILTERED:  # only probes are filtered
            self._decide(group)
        elif outcome == GroupOutcome.KEPT:  # only continuations are kept
            self._finish(group)
        elif outcome == GroupOutcome.STALE:
            self._continue_after_stale(group)
        elif role(group) == CONTINUATION:  # aborted, restored or missing reward
            self._metrics["continuation_retries"] += 1
            self._requeue_group(group[0], CONTINUATION, self._args.n_samples_per_prompt)
        elif outcome in FAILED_OUTCOMES:  # an aborted or restored probe is probed again
            self._metrics["probe_retries"] += 1
            self._requeue_group(group[0], PROBE, self._probe_size)

    def merge_before_filter(self, entry: DataBufferInput) -> None:
        """Put a continuation's probe, if still fresh enough, in front of it."""
        group = entry.group
        if not self._merge or role(group) != CONTINUATION:
            return
        if (pending := self._pending.get(group[0].group_index)) is None:
            return
        newest = group_weight_version_stats(group).newest_version
        if pending.samples and _is_stale(pending.samples, newest, self._args.max_weight_staleness):
            pending.samples = []
        group[:0] = pending.samples

    def prune_stale(self, entry: DataBufferInput, *, current_version: int | None) -> None:
        """A merged group goes stale by its probe first: drop the probe, whose rewards stay in the baseline."""
        probe = [sample for sample in entry.group if _role(sample) == PROBE]
        if probe and _is_stale(probe, current_version, self._args.max_weight_staleness):
            entry.group = [sample for sample in entry.group if _role(sample) != PROBE]

    def check_trained_group(self, group: list[Sample], *, n_samples_per_prompt: int) -> None:
        sizes = (
            {n_samples_per_prompt, n_samples_per_prompt + self._probe_size} if self._merge else {n_samples_per_prompt}
        )
        assert len(group) in sizes, f"expected a group of {sorted(sizes)} samples, got {len(group)}"

    def rollout_metrics(self, groups: list[list[Sample]]) -> dict[str, float]:
        merged = sum(any(_role(sample) == PROBE for sample in iter_samples(group)) for group in groups)
        return {"rollout/early_exit/merged_probe_fraction": merged / max(1, len(groups))}

    def collect_metrics(self) -> dict[str, float]:
        counts, self._metrics = self._metrics, Counter()
        names = (
            "probes",
            "continued",
            "exits_below_min",
            "exits_above_max",
            "stale_continuations",
            "continuation_retries",
            "probe_retries",
        )
        metrics = {name: counts[name] for name in names}
        metrics["pending_probes"] = len(self._pending)
        metrics["continued_fraction"] = counts["continued"] / max(1, counts["probes"])
        metrics["probe_pass_rate_mean"] = counts["probe_passes"] / max(1, counts["probe_samples"])
        return {f"rollout/early_exit/{name}": value for name, value in metrics.items()}

    def state_dict(self) -> Any:
        return {"pending": dict(self._pending)}

    def load_state_dict(self, state: Any) -> None:
        assert not self._pending, "restore early_exit before any group finished"
        self._pending = dict(state["pending"])

    # ------------------------------- decisions -------------------------------

    def _decide(self, probe: list[Sample]) -> None:
        rewards = _rewards(self._args, probe)
        passes = sum(is_correct_reward(reward) for reward in rewards)
        self._metrics["probes"] += 1
        self._metrics["probe_passes"] += passes
        self._metrics["probe_samples"] += len(probe)
        pass_rate = passes / len(probe)
        if not probe_continues(self._args, pass_rate):
            low = self._args.early_exit_min_probe_pass_rate
            below = pass_rate == 0 if low is None else pass_rate < low
            self._metrics["exits_below_min" if below else "exits_above_max"] += 1
            return
        self._metrics["continued"] += 1
        if self._merge:
            self._pending[probe[0].group_index] = PendingProbe(
                retry_template=probe[0],
                samples=list(probe),
                reward_sum=sum(rewards),
                reward_sq_sum=_sq_sum(rewards),
                sample_count=len(probe),
            )
        self._requeue_group(probe[0], CONTINUATION, self._args.n_samples_per_prompt)

    def _finish(self, group: list[Sample]) -> None:
        """Stamp a merged group with a baseline over the whole probe, including samples too stale to merge."""
        if (pending := self._pending.pop(group[0].group_index, None)) is None:
            return
        rewards = _rewards(self._args, [sample for sample in group if _role(sample) == CONTINUATION])
        baseline = {
            "sum": pending.reward_sum + sum(rewards),
            "sq_sum": pending.reward_sq_sum + _sq_sum(rewards),
            "count": pending.sample_count + len(rewards),
        }
        for sample in group:
            sample.metadata[REWARD_BASELINE_KEY] = dict(baseline)

    def _continue_after_stale(self, group: list[Sample]) -> None:
        """A stale continuation is regenerated. A merged group's probe waits for it again, unless it was pruned."""
        self._metrics["stale_continuations"] += 1
        stamp = group[0].metadata.get(REWARD_BASELINE_KEY)
        if self._merge and stamp is not None:
            continuation = _rewards(self._args, [sample for sample in group if _role(sample) == CONTINUATION])
            probe = [sample for sample in group if _role(sample) == PROBE]
            self._pending[group[0].group_index] = PendingProbe(
                retry_template=group[0],
                samples=probe,
                reward_sum=stamp["sum"] - sum(continuation),
                reward_sq_sum=stamp["sq_sum"] - _sq_sum(continuation),
                sample_count=stamp["count"] - len(continuation),
            )
        self._requeue_group(group[0], CONTINUATION, self._args.n_samples_per_prompt)

    def _requeue_group(self, template: Sample, group_role: str, num_samples: int) -> None:
        group = make_retry_group(template, sample_indices=self._reserve_sample_indices(num_samples))
        for sample in group:
            sample.metadata[EARLY_EXIT_ROLE_KEY] = group_role
        self.requeue(group)


def _role(sample: Sample) -> str:
    return sample.metadata.get(EARLY_EXIT_ROLE_KEY, PROBE)


def _is_stale(samples: list[Sample], current_version: int | None, max_staleness: int | None) -> bool:
    staleness = group_staleness(samples, current_version)
    return max_staleness is not None and staleness is not None and staleness > max_staleness


def _rewards(args, group: list[Sample]) -> list[float]:
    return [sample.get_reward_value(args) for sample in group]


def _sq_sum(rewards: list[float]) -> float:
    return sum(reward * reward for reward in rewards)
