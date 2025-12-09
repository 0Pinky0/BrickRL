import multiprocessing as mp
from typing import Optional, Callable, Type, Any

import gymnasium as gym
from brl.runner.components.replay_buffer import EpisodicReplayBuffer
from .worker_base import WorkerBase


class RolloutWorker(WorkerBase):
    def __init__(
            self,
            env_creator: Callable[[...], gym.Env],
            replay_buffer: EpisodicReplayBuffer,
            shutdown_event: Type[mp.Event],
            env_kwargs: Optional[dict] = None,
    ):
        self._replay_buffer = replay_buffer
        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator

        self._traj_id = 0
        self._env: Optional[gym.Env] = None
        super().__init__('RolloutWorker', shutdown_event)

    def _on_start(self):
        self._env = self._env_creator(**self._env_kwargs)

    def _worker_step(self):
        # Request available trajectory
        self._traj_id = self._replay_buffer.
        observation, _ = self._env.reset()
        max_step = self._replay_buffer.max_episode_steps
        pass

    def _on_shutdown(self):
        self._env.close()

    def _request_action(self):
        pass