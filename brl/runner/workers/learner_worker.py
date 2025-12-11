import logging

import torch
from torch import multiprocessing as mp
from typing import Type, Optional

from .worker_base import Worker
from ..components import EpisodicReplayBuffer, SharedModelWeights
from ...agents import AgentBase


class LearnerWorker(Worker):
    def __init__(
            self,
            agent: AgentBase,
            shared_weights: SharedModelWeights,
            replay_buffer: EpisodicReplayBuffer,
            train_batch_size: int,
            shutdown_event: Type[mp.Event],
            logger: Optional[logging.Logger] = None,
    ):
        self._agent = agent
        self._shared_weights = shared_weights
        self._replay_buffer = replay_buffer
        self._train_batch_size = train_batch_size

        self._train_step = 0
        super().__init__(f'LearnerWorker', shutdown_event, logger)

    def _on_start(self):
        # self._upload_weights()
        pass

    def _on_shutdown(self):
        pass

    def _on_work(self):
        # Request available trajectory
        processed_traj = []
        for _ in range(self._train_batch_size):
            request_traj = self._replay_buffer.fetch_available_trajectory()
            processed_traj.append(request_traj)

        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        train_batch = self._replay_buffer.get_batch(traj_indices)
        # self._upload_weights()

        self._replay_buffer.release_trajectories(traj_indices)
        self._train_step += 1
        self._logger.info(f'Train step {self._train_step}')

    def _upload_weights(self):
        self._shared_weights.update_weights(self._agent.model)
