import queue
from enum import Enum
from typing import Type, Optional

import torch
from torch import multiprocessing as mp

from .worker_base import Worker
from ..components import RolloutBuffer, SharedModelWeights, ReplayBuffer, SharedMetrics
from ...agent import BRLAgent


class LearnerState(Enum):
    FETCHING = 0
    TRAINING = 1


class LearnerWorker(Worker):
    def __init__(
            self,
            agent: BRLAgent,
            weight_server: SharedModelWeights,
            rollout_buffer: RolloutBuffer,
            train_batch_size: int,
            shutdown_event: Type[mp.Event],
            learning_rate: float,
            min_replay_size: int,
            max_replay_size: int,
            replay_period: int,
            replay_epochs: int,
            memmap: bool,
            memmap_path: str = None,
            shared_metrics: Optional[SharedMetrics] = None,
            report_queue: Optional[mp.Queue] = None,
            log_dir: str = None,
            checkpoint_save_interval: int = 0,
    ):
        super().__init__(f'LearnerWorker', shutdown_event, report_queue, shared_metrics)
        self.agent = agent
        self.weight_server = weight_server
        self.rollout_buffer = rollout_buffer
        self.train_batch_size = train_batch_size
        self.min_replay_size = min_replay_size
        self.max_replay_size = max_replay_size
        self.replay_period = replay_period
        self.replay_epochs = replay_epochs
        self.learning_rate = learning_rate

        self.memmap = memmap
        self.memmap_path = memmap_path

        self.log_dir = log_dir
        self.save_interval = checkpoint_save_interval
        self.last_save_env_step = 0
        self.train_step = 0

        self.collected = 0

        self._local_buffer: Optional[ReplayBuffer] = None
        self._optimizer: Optional[torch.optim.Optimizer] = None

    @property
    def device(self):
        return self.agent.device

    def _on_start(self):
        self.allocate_resource(niceness=0)
        # TODO: Maybe compile?
        num_gpus = torch.cuda.device_count()
        desired_cuda_core = self.worker_id % num_gpus
        desired_device = torch.device(f'cuda:{desired_cuda_core}' if num_gpus > 0 else 'cpu')
        self.agent.to(device=desired_device)
        self.weight_server.load_weights(self.agent.model)
        self.agent.init_target_model()

        self._local_buffer = ReplayBuffer(
            data_spec=self.rollout_buffer.buffer[0, 0],
            capacity=self.max_replay_size,
            sequence_length=self.rollout_buffer.sequence_length,
            device=self.device,
            memmap=self.memmap,
            memmap_path=self.memmap_path,
        )
        self._optimizer = torch.optim.Adam(self.agent.model.parameters(), lr=self.learning_rate)

        self.collected = 0

    def _on_shutdown(self):
        pass

    @torch.enable_grad()
    def _learn_step(self, batch):
        loss, metrics = self.agent.forward_train(batch)
        loss.backward()
        self._optimizer.step()
        self._optimizer.zero_grad()
        self.agent.maybe_update_target_model()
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

    def _save_checkpoint(self, env_step: int):
        if self.log_dir is None:
            return

        import os
        path = os.path.join(self.log_dir, f'ckpt_step_{env_step}.pt')

        checkpoint = {
            'model_state_dict': self.agent.model.state_dict(),
            'optimizer_state_dict': self._optimizer.state_dict(),
            'env_step': env_step,
            'train_step': self.train_step,
        }
        try:
            torch.save(checkpoint, path)
            self.logger.info(f"[{self._worker_name}] Saved checkpoint to {path}")
        except Exception as e:
            self.logger.error(f"[{self._worker_name}] Failed to save checkpoint: {e}")

    def _check_and_save(self):
        if self.save_interval < 0:
            return

        should_save = False

        # Query current env_step
        val = self.query_metric('env_step')
        current_env_step = int(val) if val is not None else 0

        if self.save_interval == 0:
            # Default: every 100 train steps
            if self.train_step > 0 and self.train_step % 100 == 0:
                should_save = True
        else:
            # Interval based on env_step
            if current_env_step - self.last_save_env_step >= self.save_interval:
                should_save = True
                self.last_save_env_step = current_env_step

        if should_save:
            self._save_checkpoint(current_env_step)

    def _on_work(self):
        # Request available trajectory
        processed_traj = [self.rollout_buffer.fetch_available_trajectory()]
        while len(processed_traj) < self.replay_period - self.collected:
            try:
                request_traj = self.rollout_buffer.fetch_available_trajectory(block=False)
            except queue.Empty:
                break
            processed_traj.append(request_traj)
        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        batches_to_insert = self.rollout_buffer.get_trajectories(traj_indices)
        if self._local_buffer.storage_device != batches_to_insert.device:
            batches_to_insert = batches_to_insert.to(self._local_buffer.storage_device, non_blocking=True)
        self._local_buffer.insert(batches_to_insert)
        self.rollout_buffer.release_trajectories(traj_indices)
        self.collected += len(batches_to_insert)

        if self.collected == self.replay_period:
            self.collected = 0
            if len(self._local_buffer) >= self.min_replay_size:
                for epoch in range(self.replay_epochs):
                    train_batch = self._local_buffer.sample(self.train_batch_size)
                    loss, metrics = self._learn_step(train_batch)
                    self._upload_weights()
                    self._report_metrics(metrics)
                    self.train_step += 1
                self._check_and_save()

    def _upload_weights(self):
        self.weight_server.update_weights(self.agent.model)
