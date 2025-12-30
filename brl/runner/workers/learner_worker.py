from enum import Enum
from typing import Type, Optional

import torch
from torch import multiprocessing as mp

from .worker_base import Worker
from ..components import SharedIPCBuffer, SharedModelWeights, LearnerReplayBuffer
from ...agent import BRLAgent


class LearnerState(Enum):
    FETCHING = 0
    TRAINING = 1


class LearnerWorker(Worker):
    def __init__(
            self,
            agent: BRLAgent,
            weight_server: SharedModelWeights,
            replay_buffer: SharedIPCBuffer,
            train_batch_size: int,
            shutdown_event: Type[mp.Event],
            learning_rate: float,
            report_queue: Optional[mp.Queue] = None,
    ):
        super().__init__(f'LearnerWorker', shutdown_event, report_queue)
        # try:
        #     psutil.Process().nice(0)
        # except psutil.AccessDenied:
        #     self.logger.warning('Low niceness requires sudo!')
        self._agent = agent
        self.device = self._agent.device
        self._shared_weights = weight_server
        self._shared_buffer = replay_buffer
        self._local_buffer = LearnerReplayBuffer(

        )
        self._train_batch_size = train_batch_size
        self._loss_module = self._agent.get_loss_module()
        # if hasattr(torch, 'compile'):
        #     self._loss_module = torch.compile(self._loss_module)
        #     self.logger.info('Loss module compiled!')

        self._optimizer = torch.optim.Adam(self._agent.model.parameters(), lr=learning_rate)

    def _on_start(self):
        self._upload_weights()

    def _on_shutdown(self):
        pass

    @torch.enable_grad()
    def _learn_step(self, batch):
        loss, metrics = self._loss_module(batch)
        loss.backward()
        self._optimizer.step()
        self._optimizer.zero_grad()
        return loss, metrics

    @torch.inference_mode()
    def _report_metrics(self, metrics: dict[str, torch.Tensor]):
        self.advance_step(
            step_count=1,
            step_type='train_step',
        )
        for key, tensor in metrics.items():
            self.report(
                tag='Learner',
                key=key,
                value=tensor.mean().item(),
                step_type='train_step',
                agg_method='none',
            )

    def _on_work(self):
        # Request available trajectory
        processed_traj = []
        for _ in range(self._train_batch_size):
            request_traj = self._shared_buffer.fetch_available_trajectory()
            processed_traj.append(request_traj)

        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        train_batch = self._shared_buffer.get_trajectories(traj_indices).to(self.device, non_blocking=True)
        loss, metrics = self._learn_step(train_batch)
        self._upload_weights()

        self._shared_buffer.release_trajectories(traj_indices)
        self._report_metrics(metrics)

    def _upload_weights(self):
        self._shared_weights.update_weights(self._agent.model)
