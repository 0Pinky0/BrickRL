import torch
from tensordict import TensorDict

from brl.runner.components.replay_buffer import RolloutBuffer


def test_request_version_invalidated_on_reset(sample_recipe):
    rollout_buffer = RolloutBuffer(
        data_spec=sample_recipe,
        capacity=2,
        sequence_length=3,
    )
    traj_idx = rollout_buffer.request_trajectory()
    rollout_buffer.submit_action_request(traj_idx, player_ids=[0])
    request = rollout_buffer.fetch_action_request()
    assert rollout_buffer.is_request_current(request)

    rollout_buffer.reset_trajectory(traj_idx)
    assert not rollout_buffer.is_request_current(request)


def test_fetch_action_request_legacy_payloads(sample_recipe):
    rollout_buffer = RolloutBuffer(
        data_spec=sample_recipe,
        capacity=2,
        sequence_length=3,
    )
    traj_idx = rollout_buffer.request_trajectory()
    queue = rollout_buffer._action_request_queues['default']

    queue.put(traj_idx)
    req = rollout_buffer.fetch_action_request()
    assert req.traj_idx == traj_idx
    assert req.version == rollout_buffer.get_trajectory_version(traj_idx)
    assert req.player_ids is None

    queue.put((traj_idx, [0, 1]))
    req = rollout_buffer.fetch_action_request()
    assert req.traj_idx == traj_idx
    assert req.version == rollout_buffer.get_trajectory_version(traj_idx)
    assert req.player_ids == (0, 1)

    queue.put((traj_idx, req.version, [1]))
    req = rollout_buffer.fetch_action_request()
    assert req.traj_idx == traj_idx
    assert req.version == rollout_buffer.get_trajectory_version(traj_idx)
    assert req.player_ids == (1,)


def test_fetch_action_request_invalid_index_raises(sample_recipe):
    rollout_buffer = RolloutBuffer(
        data_spec=sample_recipe,
        capacity=2,
        sequence_length=3,
    )
    queue = rollout_buffer._action_request_queues['default']
    queue.put(999)
    try:
        rollout_buffer.fetch_action_request()
    except RuntimeError as exc:
        assert "Trajectory index out of range" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError for invalid trajectory index")


def test_request_trajectory_timeout(sample_recipe):
    rollout_buffer = RolloutBuffer(
        data_spec=sample_recipe,
        capacity=1,
        sequence_length=3,
    )
    rollout_buffer.request_trajectory()
    try:
        rollout_buffer.request_trajectory(timeout=0.01)
    except RuntimeError as exc:
        assert "Timed out waiting for a free trajectory slot" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError for timeout")


def test_consume_action_advances_cursor(rollout_buffer):
    traj_idx = rollout_buffer.request_trajectory()
    actions = torch.tensor([2], dtype=torch.long)
    agent_outputs = TensorDict({'action': actions}, batch_size=[1])

    rollout_buffer.write_actions(torch.tensor([traj_idx]), agent_outputs)
    rollout_buffer.set_action_ready(traj_idx)
    action = rollout_buffer.consume_action(traj_idx)

    assert action == 2
    assert rollout_buffer.cursors[traj_idx].item() == 1
