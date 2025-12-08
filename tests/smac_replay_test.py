from typing import Callable

import torch
from gymnasium import Env
from tensordict import TensorDict


def get_replay_buffer(
        env_creator: Callable[[], Env],
        num_trajs: int,
        traj_len: int,
        device: torch.device,
):
    # Allocate buffer memory
    dummy_env = env_creator()
    dummy_obs = dummy_env.observation_space.sample()
    dummy_action = dummy_env.action_space.sample()
    del dummy_env
    _replay_buffer = TensorDict(
        {
            'observation': dummy_obs,
            'action': dummy_action,
            'reward': torch.zeros((), dtype=torch.float32),
            'terminated': torch.zeros((), dtype=torch.int64),
            'truncated': torch.zeros((), dtype=torch.int64),
        },
    )
    _replay_buffer = (
        _replay_buffer
        .unsqueeze(0)
        .unsqueeze(0)
        .expand(traj_len + 1, num_trajs)
        .clone()
    )
    _replay_buffer.to(device)
    return _replay_buffer


if __name__ == '__main__':
    pass
