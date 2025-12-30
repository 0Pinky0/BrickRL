"""
Inference Worker for Episodic Collection

This module provides inference workers that run model inference
in separate processes, synchronizing weights periodically from shared memory.
"""
from typing import Type

import queue
import psutil
import torch
import torch.multiprocessing as mp
from typing import Optional, Type

from .worker_base import Worker, WorkerPool
from ..components import SharedIPCBuffer, SharedModelWeights
from ...agent import BRLAgent


class InferenceWorker(Worker):
    """
    Inference worker that processes inference requests in batches.

    The worker maintains a copy of the model and periodically
    synchronizes weights from shared memory. It batches multiple
    inference requests together for efficient GPU utilization.
    """

    def __init__(
            self,
            agent: BRLAgent,
            shared_weights: SharedModelWeights,
            replay_buffer: SharedIPCBuffer,
            inference_batch_size: int,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
    ):
        super().__init__('InferenceWorker', shutdown_event, report_queue)
        # try:
        #     psutil.Process().nice(2)
        # except psutil.AccessDenied:
        #     self.logger.warning('Low niceness requires sudo!')

        self.agent = agent
        self._shared_weights = shared_weights
        self._replay_buffer = replay_buffer
        self.device = self.agent.device

        self.inference_batch_size = inference_batch_size

        self._local_weight_version = -1
        self._batches_processed = 0

    def _on_start(self):
        # Initialize model
        for p in self.agent.model.parameters():
            p.requires_grad = False  # we don't train anything here
        self.agent.model.eval()

        # Initial weight sync
        self._sync_weights()

    def _on_shutdown(self):
        return

    def _on_work(self):
        # Block for the first request to avoid busy waiting, then try to top up
        # the batch with whatever is currently available (partial batch allowed).
        processed_traj = [self._replay_buffer.fetch_action_request()]
        while len(processed_traj) < self.inference_batch_size:
            try:
                request_traj = self._replay_buffer.fetch_action_request(block=False)
            except queue.Empty:
                break
            processed_traj.append(request_traj)

        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        infer_batch = self._replay_buffer.get_batch(traj_indices).to(self.device, non_blocking=True)
        agent_outputs = self.agent.forward_explore(infer_batch)
        self._replay_buffer.write_actions(traj_indices, agent_outputs)

        # Always signal readiness to unblock RolloutWorkers
        # Even if we didn't write anything (because it was out of bounds), 
        # we must wake up the worker so it can check its own state (or crash/finish).
        for traj_idx in traj_indices:
            self._replay_buffer._action_ready_events[traj_idx].set()

        self._batches_processed += 1
        self._sync_weights()

    def _sync_weights(self):
        """Synchronize weights from shared memory."""
        current_version = self._shared_weights.version
        if current_version > self._local_weight_version:
            self._local_weight_version = self._shared_weights.load_weights(self.agent.model)


class InferenceWorkerPool(WorkerPool):
    """
    Pool of inference workers for distributed inference.

    Manages multiple inference workers and provides a simple interface
    for submitting inference requests.
    """
    worker_cls = InferenceWorker

    def __init__(
            self,
            num_workers: int,
            agent: BRLAgent,
            shared_weights: SharedModelWeights,
            replay_buffer: SharedIPCBuffer,
            inference_batch_size: int,
            report_queue: Optional[mp.Queue] = None,
    ):
        self._shutdown_event = mp.Event()
        super().__init__(
            num_workers,
            agent=agent,
            shared_weights=shared_weights,
            replay_buffer=replay_buffer,
            inference_batch_size=inference_batch_size,
            report_queue=report_queue,
        )
