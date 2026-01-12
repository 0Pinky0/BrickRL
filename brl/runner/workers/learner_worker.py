import queue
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
            rollout_buffer: SharedIPCBuffer,
            train_batch_size: int,
            shutdown_event: Type[mp.Event],
            learning_rate: float,
            reset_buffer_after_learn: bool = True,
            report_queue: Optional[mp.Queue] = None,
    ):
        super().__init__(f'LearnerWorker', shutdown_event, report_queue)
        self.agent = agent
        self.device = self.agent.device
        self._shared_weights = weight_server
        self._shared_buffer = rollout_buffer
        self._train_batch_size = train_batch_size
        self.max_replay_size = train_batch_size
        self.min_replay_size = train_batch_size
        self.reset_buffer_after_learn = reset_buffer_after_learn

        self._local_buffer = LearnerReplayBuffer(
            data_spec=rollout_buffer.buffer[0, 0],
            capacity=self.max_replay_size,
            sequence_length=self._shared_buffer.sequence_length,
            device=self.device,
        )
        # TODO: Maybe compile?

        self._optimizer = torch.optim.Adam(self.agent.model.parameters(), lr=learning_rate)

    def _on_start(self):
        self._shared_weights.load_weights(self.agent.model)

    def _on_shutdown(self):
        pass

    @torch.enable_grad()
    def _learn_step(self, batch):
        loss, metrics = self.agent.forward_train(batch)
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
        processed_traj = [self._shared_buffer.fetch_available_trajectory()]
        while len(processed_traj) < self.max_replay_size - len(self._local_buffer):
            try:
                request_traj = self._shared_buffer.fetch_available_trajectory(block=False)
            except queue.Empty:
                break
            processed_traj.append(request_traj)
        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        new_batch = self._shared_buffer.get_trajectories(traj_indices).to(self.device, non_blocking=True)
        self._local_buffer.insert(new_batch)
        self._shared_buffer.release_trajectories(traj_indices)

        if len(self._local_buffer) >= self.min_replay_size:
            # train_batch = self._local_buffer.sample(self._train_batch_size)
            train_batch = self._local_buffer._buffer[:]
            loss, metrics = self._learn_step(train_batch)
            self._upload_weights()
            self._report_metrics(metrics)
            if self.reset_buffer_after_learn:
                self._local_buffer.reset()

        # processed_traj = []
        # for _ in range(self._train_batch_size):
        #     request_traj = self._shared_buffer.fetch_available_trajectory()
        #     processed_traj.append(request_traj)
        # traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        # train_batch = self._shared_buffer.get_trajectories(traj_indices).to(self.device, non_blocking=True)
        # loss, metrics = self._learn_step(train_batch)
        # self._upload_weights()
        # self._shared_buffer.release_trajectories(traj_indices)
        # self._report_metrics(metrics)

    def _upload_weights(self):
        self._shared_weights.update_weights(self.agent.model)
