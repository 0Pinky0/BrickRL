from typing import Callable

import torch
from gymnasium import Env
from gymnasium.vector import AsyncVectorEnv
from tensordict import TensorDict


class OnPolicyRunner:
    def __init__(
            self,
            agent,
            env_creator: Callable[[], Env],
            num_envs: int,
            rollout_len: int,
            device: torch.device,
    ):
        self.device = device
        # Init model and env
        # TODO: Consider auto configurable models
        self.agent = agent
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
            .to(self.device)
        )
        self._buffer_ptr = 0
        # Assign initial state
        init_obs, _ = self._envs.reset()
        self._replay_buffer['observation'][0] = init_obs

    def single_rollout(self):
        self._buffer_ptr = 0
        for _ in range(self.rollout_len):
            actions = self.agent(
                self._replay_buffer['observation'][self._buffer_ptr].to(self.agent.device)
            ).to(self.device)
            obs, reward, terminated, truncated, _ = self._envs.step(actions)
            self._replay_buffer['reward'][self._buffer_ptr] = torch.from_numpy(reward)
            self._replay_buffer['terminated'][self._buffer_ptr] = torch.from_numpy(terminated)
            self._replay_buffer['truncated'][self._buffer_ptr] = torch.from_numpy(truncated)
            self._buffer_ptr += 1
            self._replay_buffer['observation'][self._buffer_ptr] = obs

