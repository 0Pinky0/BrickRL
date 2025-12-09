"""
Inference Worker for Episodic Collection

This module provides inference workers that run model inference
in separate processes, synchronizing weights periodically from shared memory.
"""

import torch
import torch.multiprocessing as mp
from torch import nn
from typing import Optional, Callable, Any, Dict
from dataclasses import dataclass
from queue import Empty
import time

from .worker_base import WorkerBase
from ..components.weight_sync import SharedModelWeights


@dataclass
class InferenceWorkerConfig:
    """Configuration for inference workers."""
    worker_id: int
    device: str = "cpu"
    batch_timeout: float = 0.01  # Seconds to wait for batch
    weight_sync_interval: int = 10  # Sync weights every N batches
    max_batch_size: int = 32  # Maximum inference batch size


class InferenceRequest:
    """Request for inference from rollout workers."""
    __slots__ = ['traj_idx', 'observation', 'response_event', 'action']

    def __init__(self, traj_idx: int, observation: Any):
        self.traj_idx = traj_idx
        self.observation = observation
        self.response_event = mp.Event()
        self.action = None  # Will be filled by inference worker


class InferenceWorker(WorkerBase):
    """
    Inference worker that processes inference requests in batches.

    The worker maintains a copy of the model and periodically
    synchronizes weights from shared memory. It batches multiple
    inference requests together for efficient GPU utilization.
    """

    def __init__(
            self,
            config: InferenceWorkerConfig,
            model_factory: Callable[[], nn.Module],
            shared_weights: SharedModelWeights,
            request_queue: mp.Queue,
            shutdown_event: mp.Event,
    ):
        self.config = config
        self.worker_id = config.worker_id
        self.device = torch.device(config.device)
        self.model_factory = model_factory
        self.shared_weights = shared_weights
        self.request_queue = request_queue
        self.shutdown_event = shutdown_event

        self._model: Optional[nn.Module] = None
        self._local_weight_version = -1
        self._batches_processed = 0

        super().__init__(f'InferenceWorker-{self.worker_id}', shutdown_event)

    def _on_start(self):
        # Initialize model
        self._model = self.model_factory()
        self._model.to(self.device)
        self._model.eval()

        # Initial weight sync
        self._sync_weights()

    def _worker_step(self):
        # Collect batch of requests
        requests = self._collect_batch()

        if not requests:
            return

        # Process batch
        self._process_batch(requests)

        # Periodic weight sync
        self._batches_processed += 1
        if self._batches_processed % self.config.weight_sync_interval == 0:
            self._sync_weights()

    def _on_shutdown(self):
        pass

    def _collect_batch(self) -> list:
        """Collect a batch of inference requests."""
        requests = []
        deadline = time.time() + self.config.batch_timeout

        while len(requests) < self.config.max_batch_size:
            remaining = deadline - time.time()
            if remaining <= 0:
                break

            try:
                request = self.request_queue.get(timeout=min(remaining, 0.001))
                requests.append(request)
            except Empty:
                # If we have some requests, process them
                if requests:
                    break

        return requests

    def _process_batch(self, requests: list):
        """Process a batch of inference requests."""
        if not requests:
            return

        # Batch observations
        observations = self._batch_observations([r.observation for r in requests])

        # Run inference
        with torch.no_grad():
            actions = self._infer(observations)

        # Distribute results
        for i, request in enumerate(requests):
            if isinstance(actions, torch.Tensor):
                request.action = actions[i].cpu()
            else:
                request.action = actions[i]
            request.response_event.set()

    def _batch_observations(self, observations: list) -> Any:
        """Batch observations for inference."""
        if len(observations) == 0:
            return None

        first = observations[0]

        if isinstance(first, dict):
            # Dict observations
            batched = {}
            for key in first.keys():
                if isinstance(first[key], torch.Tensor):
                    batched[key] = torch.stack([
                        obs[key] for obs in observations
                    ]).to(self.device)
                else:
                    batched[key] = torch.tensor([
                        obs[key] for obs in observations
                    ]).to(self.device)
            return batched
        elif isinstance(first, torch.Tensor):
            return torch.stack(observations).to(self.device)
        else:
            return torch.tensor(observations).to(self.device)

    def _infer(self, observations: Any) -> torch.Tensor:
        """
        Run model inference on batched observations.

        Override this method for custom inference logic.
        Default implementation assumes model returns (values, actions) or just actions.
        """
        output = self._model(observations)

        if isinstance(output, tuple):
            # Assume (values, actions) or (q_values, q_logits)
            values_or_q = output[0]
            # Take argmax for discrete actions
            if values_or_q.dim() >= 2:
                actions = torch.argmax(values_or_q, dim=-1)
            else:
                actions = values_or_q
        else:
            actions = output

        return actions

    def _sync_weights(self):
        """Synchronize weights from shared memory."""
        if self._model is None:
            return

        current_version = self.shared_weights.version
        if current_version > self._local_weight_version:
            self._local_weight_version = self.shared_weights.load_weights(self._model)


class InferenceWorkerPool:
    """
    Pool of inference workers for distributed inference.

    Manages multiple inference workers and provides a simple interface
    for submitting inference requests.
    """

    def __init__(
            self,
            num_workers: int,
            model_factory: Callable[[], nn.Module],
            shared_weights: SharedModelWeights,
            devices: Optional[list] = None,
            **worker_kwargs,
    ):
        self.num_workers = num_workers
        self.model_factory = model_factory
        self.shared_weights = shared_weights

        # Default to CPU if no devices specified
        if devices is None:
            devices = ["cpu"] * num_workers
        elif len(devices) < num_workers:
            # Cycle through devices
            devices = [devices[i % len(devices)] for i in range(num_workers)]

        self._request_queue = mp.Queue()
        self._shutdown_event = mp.Event()

        # Create workers
        self._workers = []
        for i in range(num_workers):
            config = InferenceWorkerConfig(
                worker_id=i,
                device=devices[i],
                **worker_kwargs,
            )
            worker = InferenceWorker(
                config=config,
                model_factory=model_factory,
                shared_weights=shared_weights,
                request_queue=self._request_queue,
                shutdown_event=self._shutdown_event,
            )
            self._workers.append(worker)

    def start(self):
        """Start all inference workers."""
        for worker in self._workers:
            worker.start()

    def shutdown(self, timeout: float = 5.0):
        """Shutdown all inference workers."""
        self._shutdown_event.set()

        for worker in self._workers:
            worker.join(timeout=timeout / self.num_workers)

        # Force terminate any remaining
        for worker in self._workers:
            worker.terminate()

    def submit_request(self, traj_idx: int, observation: Any) -> InferenceRequest:
        """
        Submit an inference request.

        Args:
            traj_idx: Trajectory index (for tracking)
            observation: Observation to run inference on

        Returns:
            InferenceRequest object. Call request.response_event.wait()
            then access request.action for the result.
        """
        request = InferenceRequest(traj_idx, observation)
        self._request_queue.put(request)
        return request

    def infer_sync(self, traj_idx: int, observation: Any, timeout: float = 1.0) -> Any:
        """
        Submit request and wait for result synchronously.

        Args:
            traj_idx: Trajectory index
            observation: Observation to run inference on
            timeout: Maximum time to wait for result

        Returns:
            Action from inference
        """
        request = self.submit_request(traj_idx, observation)
        if request.response_event.wait(timeout=timeout):
            return request.action
        else:
            raise TimeoutError(f"Inference request timed out after {timeout}s")
