from argparse import Namespace

from miles.rollout.fully_async_data_buffer import DataBufferInput
from miles.rollout.resampling import GroupOutcome, NoResampling, ResampleOnFailure
from miles.utils.types import Sample


def _group(index: int) -> list[Sample]:
    return [Sample(index=index, group_index=index)]


class TestResamplingQueue:
    def test_requeued_groups_go_out_oldest_first_and_ahead_of_new_prompts(self):
        admissions = []
        policy = ResampleOnFailure(admission_changed=lambda: admissions.append(True))
        first, second = _group(1), _group(2)
        policy.requeue(first)
        policy.requeue(second)

        assert admissions == [True, True]
        assert policy.next_group(lambda: _group(99)) is first
        assert policy.next_group(lambda: _group(99)) is second
        assert policy.next_group(lambda: _group(99))[0].index == 99

    def test_restored_groups_go_ahead_of_groups_requeued_since(self):
        policy = ResampleOnFailure()
        later = _group(3)
        policy.requeue(later)
        restored = [_group(1), _group(2)]
        policy.restore_queue(restored)

        assert policy.queued_groups() == [*restored, later]

    def test_retry_requeues_a_failed_round_reset(self):
        policy = ResampleOnFailure()
        group = _group(1)
        group[0].response = "partial"
        policy(DataBufferInput(prompt_group=group, group=group), GroupOutcome.ABORTED)

        [queued] = policy.queued_groups()
        assert queued is group and queued[0].response == ""

    def test_drop_queues_nothing(self):
        policy = NoResampling(Namespace(enable_sample_ownership_checker=False), admission_changed=lambda: None)
        group = _group(1)
        policy(DataBufferInput(prompt_group=group, group=group), GroupOutcome.ABORTED)

        assert policy.queued_groups() == []
