import torch.multiprocessing as mp

from brl.runner.workers import RolloutWorker


def test_resolve_policy_assignments_filters_invalid_ids(rollout_buffer):
    def assigner(_obs, _info):
        return {'p1': [1, 'bad', -1, 99]}

    worker = RolloutWorker(
        env_creator=lambda **_kwargs: None,
        rollout_buffer=rollout_buffer,
        shutdown_event=mp.Event(),
        worker_id=0,
        policy_names=['p0', 'p1'],
        policy_assigner=assigner,
        default_policy_name='p0',
    )

    result = worker._resolve_policy_assignments(None, {}, num_players=3)
    assert result['p1'] == [1]
    assert sorted(result['p0']) == [0, 2]
