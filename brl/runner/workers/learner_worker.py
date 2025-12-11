import logging
import multiprocessing as mp
from typing import Type, Optional

from .worker_base import Worker
from ..components.replay_buffer import EpisodicReplayBuffer


class LearnerWorker(Worker):
    def __init__(
            self,
            replay_buffer: EpisodicReplayBuffer,
            shutdown_event: Type[mp.Event],
            logger: Optional[logging.Logger] = None,
    ):
        self._replay_buffer = replay_buffer

        super().__init__(f'LearnerWorker', shutdown_event, logger)

    def _on_start(self):
        pass

    def _on_shutdown(self):
        pass

    def _on_work(self):
        # Request available trajectory
        self._traj_id = self._replay_buffer.request_trajectory()
        observation, info = self._env.reset()
        self._replay_buffer.write_transition(self._traj_id, observation)
        # Define Env Loop Variants
        done = False
        cur_step = 0
        episodic_return = 0.0
        # Begin Env Loop
        while not done:
            # Advance Environment Step
            action = self._replay_buffer.request_action(self._traj_id)
            observation, reward, terminated, truncated, info = self._env.step(action)
            self._replay_buffer.write_transition(self._traj_id, observation, reward, terminated, truncated)
            # Cumulate Variants
            cur_step += 1
            episodic_return += reward
            truncated |= cur_step >= self._max_step
            # Judge if done
            done = terminated | truncated
        self._replay_buffer.yield_trajectory(self._traj_id)
