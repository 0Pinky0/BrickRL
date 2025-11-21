from typing import Callable

import torch
from gymnasium import Env
from gymnasium.vector import AsyncVectorEnv
from tensordict import TensorDict
from torch import nn


class OnPolicyRunner:
    def __init__(
            self,
            model,
            env_creator: Callable[[], Env],
            num_envs: int,
            rollout_len: int,
            device: str,
    ):
        # Init model and env
        # TODO: Consider auto configurable models
        self.agent = model
        self.rollout_len = rollout_len
        self._envs = AsyncVectorEnv(
            [env_creator for _ in range(num_envs)],
        )
        # Allocate buffer memory
        dummy_env = env_creator()
        dummy_obs = dummy_env.observation_space.sample()
        dummy_action = dummy_env.action_space.sample()
        del dummy_env
        self._replay_buffer = TensorDict(
            {
                'observation': dummy_obs,
                'action': dummy_action,
                'reward': torch.zeros((), dtype=torch.float32),
                'terminated': torch.zeros((), dtype=torch.int64),
                'truncated': torch.zeros((), dtype=torch.int64),
            },
        )
        self._replay_buffer = (
            self._replay_buffer
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(rollout_len + 1, num_envs)
            .clone()
        )
        self._buffer_ptr = 0
        # Assign initial state
        init_obs, _ = self._envs.reset()
        self._replay_buffer['observation'][0] = init_obs

    def single_rollout(self):
        for t in range(self.rollout_len):
            actions = self.agent(self._replay_buffer['observation'][self._buffer_ptr])
            obs, reward, terminal, truncated, _ = self._envs.step(actions)
            self._buffer_ptr += 1
