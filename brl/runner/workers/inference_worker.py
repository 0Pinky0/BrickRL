"""
Inference Worker for Episodic Collection

This module provides inference workers that run model inference
in separate processes, synchronizing weights periodically from shared memory.
"""

import queue
import time
from typing import Optional, Type

import torch
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from ..components import RolloutBuffer, SharedModelWeights, SharedMetrics
from ...agent import BRLAgent


class InferenceWorker(Worker):
    """
    Inference worker that processes inference requests in batches.

    The worker maintains a copy of the model and periodically
    synchronizes weights from shared memory. It batches multiple
    inference requests together for efficient GPU utilization.
    
    Uses dynamic batching strategy inspired by sample-factory:
    - Collects requests until max_batch_size is reached OR timeout expires
    - Processes partial batches to reduce latency
    """

    def __init__(
            self,
            agent: BRLAgent,
            shared_weights: SharedModelWeights,
            replay_buffer: RolloutBuffer,
            inference_batch_size: int,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            # Dynamic batching parameters
            max_wait_time: float = 0.025,  # 25ms max wait for batch collection
            min_batch_ratio: float = 0.33,  # Process when batch >= 33% of max size
            sync_weights_interval: float = 0.0,
    ):
        super().__init__('InferenceWorker', shutdown_event, report_queue, shared_metrics)
        self.agent = agent
        self._shared_weights = shared_weights
        self._replay_buffer = replay_buffer

        self.inference_batch_size = inference_batch_size
        self.max_wait_time = max_wait_time
        self.min_batch_size = max(1, int(inference_batch_size * min_batch_ratio))
        self.sync_weights_interval = sync_weights_interval

        self._local_weight_version = -1
        self._batches_processed = 0
        self.last_sync_time = 0.0

    @property
    def device(self):
        return self.agent.device

    def _on_start(self):
        self.allocate_resource(niceness=2)
        # Initialize model
        for p in self.agent.model.parameters():
            p.requires_grad = False  # we don't train anything here
        self.agent.model.eval()

        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            desired_device = torch.device(f'cuda:{1 + self.worker_id % (num_gpus - 1)}')
        elif num_gpus == 1:
            desired_device = torch.device('cuda:0')
        else:
            desired_device = torch.device('cpu')
        self.agent.to(device=desired_device)
        # Initial weight sync
        self._sync_weights()

    def _on_shutdown(self):
        return

    def _collect_requests(self) -> list[int]:
        """
        Collect inference requests using dynamic batching strategy.
        
        Strategy (similar to sample-factory):
        1. Block for the first request to avoid busy waiting
        2. Then try to collect more requests with timeout
        3. Process when:
           - Batch is full (max_batch_size reached)
           - Timeout expired AND batch >= min_batch_size
        
        Returns:
            List of trajectory indices to process
        """
        # Block for the first request
        processed_traj = [self._replay_buffer.fetch_action_request()]
        start_time = time.time()
        
        while len(processed_traj) < self.inference_batch_size:
            elapsed = time.time() - start_time
            
            # Check if we should process partial batch
            if elapsed >= self.max_wait_time and len(processed_traj) >= self.min_batch_size:
                break
            
            # Calculate remaining time for timeout
            remaining_time = max(0.001, self.max_wait_time - elapsed)
            
            try:
                request_traj = self._replay_buffer.fetch_action_request(
                    block=True, 
                    timeout=remaining_time
                )
                processed_traj.append(request_traj)
            except queue.Empty:
                # Timeout - process what we have if >= min_batch_size
                if len(processed_traj) >= self.min_batch_size:
                    break
                # Otherwise continue waiting (will check elapsed time on next iteration)
        
        return processed_traj

    def _on_work(self):
        # Collect requests using dynamic batching
        processed_traj = self._collect_requests()
        
        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        infer_batch = self._replay_buffer.get_batch(traj_indices).to(self.device, non_blocking=True)
        agent_outputs = self.agent.forward_inference(infer_batch)
        self._replay_buffer.write_actions(traj_indices, agent_outputs)

        # Always signal readiness to unblock RolloutWorkers
        # Even if we didn't write anything (because it was out of bounds), 
        # we must wake up the worker so it can check its own state (or crash/finish).
        for traj_idx in traj_indices:
            self._replay_buffer._action_ready_events[traj_idx].set()

        self._batches_processed += 1
        if time.time() - self.last_sync_time > self.sync_weights_interval:
            self._sync_weights()

    def _sync_weights(self):
        """Synchronize weights from shared memory."""
        current_version = self._shared_weights.version
        if current_version > self._local_weight_version:
            self._local_weight_version = self._shared_weights.load_weights(self.agent.model)
        self.last_sync_time = time.time()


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
            replay_buffer: RolloutBuffer,
            inference_batch_size: int,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            # Dynamic batching parameters
            max_wait_time: float = 0.025,
            min_batch_ratio: float = 0.33,
            sync_weights_interval: float = 0.0,
    ):
        self._shutdown_event = mp.Event()
        super().__init__(
            num_workers,
            agent=agent,
            shared_weights=shared_weights,
            replay_buffer=replay_buffer,
            inference_batch_size=inference_batch_size,
            report_queue=report_queue,
            shared_metrics=shared_metrics,
            max_wait_time=max_wait_time,
            min_batch_ratio=min_batch_ratio,
            sync_weights_interval=sync_weights_interval,
        )
