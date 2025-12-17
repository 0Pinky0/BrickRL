import logging

import torch
from torch import multiprocessing as mp
from typing import Type, Optional

from .worker_base import Worker
from ..components import EpisodicReplayBuffer, SharedModelWeights
from ...agent import AgentBase
from ...learner.objective_base import LossModule


class LearnerWorker(Worker):
    def __init__(
            self,
            agent: AgentBase,
            shared_weights: SharedModelWeights,
            replay_buffer: EpisodicReplayBuffer,
            loss_module: LossModule,
            train_batch_size: int,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            learning_rate: float = 3e-4,
            logger: Optional[logging.Logger] = None,
    ):
        self._agent = agent
        self._shared_weights = shared_weights
        self._replay_buffer = replay_buffer
        self._train_batch_size = train_batch_size
        self._loss_module = loss_module

        self._optimizer = torch.optim.Adam(self._agent.model.parameters(), lr=learning_rate)

        self._train_step = 0
        super().__init__(f'LearnerWorker', shutdown_event, report_queue)

    def _on_start(self):
        self._upload_weights()

    def _on_shutdown(self):
        pass

    def _learn_step(self, batch):
        self._optimizer.zero_grad()
        outputs = self._loss_module(batch)
        loss = outputs['loss']
        loss.backward()
        self._optimizer.step()
        return outputs

    def _on_work(self):
        # Request available trajectory
        processed_traj = []
        for _ in range(self._train_batch_size):
            request_traj = self._replay_buffer.fetch_available_trajectory()
            processed_traj.append(request_traj)

        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        train_batch = self._replay_buffer.get_trajectories(traj_indices)
        outputs = self._learn_step(train_batch)
        self._upload_weights()

        self._replay_buffer.release_trajectories(traj_indices)
        self._train_step += 1
        # self._logger.info(f'Train step {self._train_step}')

        self.report(
            key='loss',
            value=outputs['loss'].item(),
            step=self._train_step,
            agg='mean'  # Average loss over the window
        )

    def _upload_weights(self):
        self._shared_weights.update_weights(self._agent.model)
