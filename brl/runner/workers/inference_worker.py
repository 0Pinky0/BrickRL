"""
Inference Worker for Episodic Collection

This module provides inference workers that run model inference
in separate processes, synchronizing weights periodically from shared memory.

Supports both fixed and adaptive batching strategies:
- Fixed: Use pre-configured max_wait_time and min_batch_ratio
- Adaptive: Automatically tune parameters based on request arrival rate
"""

import queue
import time
from dataclasses import replace
from typing import Optional, Type

import torch
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from .adaptive_batch_controller import (
    AdaptiveBatchController,
    AdaptiveBatchConfig,
    BatchStatistics,
)
from ..components import RolloutBuffer, SharedModelWeights, SharedMetrics
from ..components.replay_buffer import ActionRequest
from ..utils.timer import Timer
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
            rollout_buffer: RolloutBuffer,
            inference_batch_size: int,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            policy_name: str = 'default',
            # Dynamic batching parameters
            max_wait_time: float = 0.025,  # 25ms max wait for batch collection
            min_batch_ratio: float = 0.33,  # Process when batch >= 33% of max size
            sync_weights_interval: float = 0.0,
            # Adaptive batching parameters
            adaptive_mode: bool = False,  # Enable adaptive parameter tuning
            adaptive_config: Optional[AdaptiveBatchConfig] = None,
    ):
        super().__init__('InferenceWorker', shutdown_event, report_queue, shared_metrics)
        self.agent = agent
        self._shared_weights = shared_weights
        self.rollout_buffer = rollout_buffer
        self.policy_name = policy_name

        self.inference_batch_size = inference_batch_size
        self.sync_weights_interval = sync_weights_interval
        
        # Adaptive batching setup
        self.adaptive_mode = adaptive_mode
        if adaptive_mode:
            # Use adaptive controller
            if adaptive_config is None:
                adaptive_config = AdaptiveBatchConfig(
                    initial_wait_time=max_wait_time,
                    initial_min_batch_ratio=min_batch_ratio,
                )
            adaptive_config = replace(
                adaptive_config,
                worker_rank=self.worker_id,
                num_workers=max(1, adaptive_config.num_workers),
            )
            self._adaptive_controller = AdaptiveBatchController(
                max_batch_size=inference_batch_size,
                config=adaptive_config,
            )
            self.max_wait_time = self._adaptive_controller.max_wait_time
            self.min_batch_size = self._adaptive_controller.min_batch_size
        else:
            # Fixed parameters
            self._adaptive_controller = None
            self.max_wait_time = max_wait_time
            self.min_batch_size = max(1, int(inference_batch_size * min_batch_ratio))

        self._local_weight_version = -1
        self.last_sync_time = 0.0

        self.infer_profile: Optional[dict[str, float]] = None
        self.infer_profile_count: Optional[int] = None
        self.last_profile_time = 0.0

    @property
    def device(self):
        return self.agent.device

    def _on_start(self):
        self.allocate_resource(niceness=2)

        num_gpus = torch.cuda.device_count()
        if num_gpus > 1:
            desired_device = torch.device(f'cuda:{1 + self.worker_id % (num_gpus - 1)}')
        elif num_gpus == 1:
            desired_device = torch.device('cuda:0')
        else:
            desired_device = torch.device('cpu')
        self.agent.to_inference_only()
        self.agent.to(device=desired_device)

        self.infer_profile = {
            'infer_batch_size': 0.0,
            'time_actor_total': 0.0,
            'time_actor_fetch': 0.0,
            'time_actor_infer': 0.0,
            'time_actor_sync': 0.0,
            'ratio_actor_fetch': 0.0,
            'ratio_actor_sync': 0.0,
        }
        # Initialize adaptive state tracking
        self._last_adaptive_state = None
        self.infer_profile_count = 0
        # Initial weight sync
        self._sync_weights()
        self.last_sync_time = time.time()
        self.last_profile_time = time.time()

    def _on_shutdown(self):
        return

    def _collect_requests(self) -> tuple[list['ActionRequest'], Optional[BatchStatistics]]:
        """
        Collect inference requests using dynamic batching strategy.
        
        Strategy (similar to sample-factory):
        1. Block for the first request to avoid busy waiting
        2. Then try to collect more requests with timeout
        3. Process when:
           - Batch is full (max_batch_size reached)
           - Timeout expired AND batch >= min_batch_size
        
        Returns:
            Tuple of (request list, BatchStatistics)
        """
        # Update parameters from adaptive controller if enabled
        if self.adaptive_mode and self._adaptive_controller is not None:
            self.max_wait_time = self._adaptive_controller.max_wait_time
            self.min_batch_size = self._adaptive_controller.min_batch_size
        
        # Estimate queue depth (non-blocking check)
        queue_depth = self.rollout_buffer.get_action_queue_depth(self.policy_name)

        # Block for the first valid request (includes initial wait)
        total_start_time = time.time()
        processed_requests: list[ActionRequest] = []
        while not processed_requests:
            if self.shutdown_event.is_set():
                return [], None
            try:
                request = self.rollout_buffer.fetch_action_request(
                    policy_name=self.policy_name,
                    block=True,
                    timeout=max(0.001, self.max_wait_time),
                )
                if self.rollout_buffer.is_request_current(request):
                    processed_requests.append(request)
            except queue.Empty:
                continue

        first_wait_time = time.time() - total_start_time

        collect_start_time = time.time()
        timed_out = False
        hard_deadline = self.max_wait_time * 2.0

        while len(processed_requests) < self.inference_batch_size:
            if self.shutdown_event.is_set():
                break
            elapsed = time.time() - collect_start_time

            # Soft deadline if we already have enough for min batch,
            # otherwise wait a bit longer to avoid deadlock.
            deadline = self.max_wait_time if len(processed_requests) >= self.min_batch_size else hard_deadline
            if elapsed >= deadline:
                timed_out = True
                break

            # Calculate remaining time for timeout
            remaining_time = max(0.001, deadline - elapsed)

            try:
                request = self.rollout_buffer.fetch_action_request(
                    policy_name=self.policy_name,
                    block=True,
                    timeout=remaining_time
                )
                if self.rollout_buffer.is_request_current(request):
                    processed_requests.append(request)
            except queue.Empty:
                # Timeout - loop will check deadline on next iteration
                pass

        end_time = time.time()
        collect_wait_time = end_time - collect_start_time
        total_wait_time = end_time - total_start_time
        batch_full = len(processed_requests) >= self.inference_batch_size

        batch_stats = BatchStatistics(
            batch_size=len(processed_requests),
            max_batch_size=self.inference_batch_size,
            collect_wait_time=collect_wait_time,
            total_wait_time=total_wait_time,
            first_wait_time=first_wait_time,
            max_wait_time=self.max_wait_time,
            queue_depth_at_start=queue_depth,
            timed_out=timed_out,
            batch_full=batch_full,
        )
        return processed_requests, batch_stats

    def _on_work(self):
        # Fetching
        with Timer() as t_fetch:
            # Collect requests using dynamic batching
            processed_requests, batch_stats = self._collect_requests()
            if not processed_requests:
                return
            processed_requests = [
                req for req in processed_requests if self.rollout_buffer.is_request_current(req)
            ]
            if not processed_requests:
                return
            traj_indices = torch.tensor([req.traj_idx for req in processed_requests], dtype=torch.long)
            player_ids_list = [req.player_ids for req in processed_requests]

        # Inference
        with Timer() as t_infer:
            infer_batch = self.rollout_buffer.get_batch(traj_indices).to(self.device, non_blocking=True)
            agent_outputs = self.agent.forward_inference(infer_batch)
            action_mask = self._build_action_mask(agent_outputs, player_ids_list)
            # Re-check validity before write to avoid stale actions
            still_valid = [self.rollout_buffer.is_request_current(req) for req in processed_requests]
            if not any(still_valid):
                return
            if not all(still_valid):
                keep_indices = torch.tensor(
                    [i for i, ok in enumerate(still_valid) if ok],
                    dtype=torch.long,
                    device=traj_indices.device,
                )
                traj_indices = traj_indices[keep_indices]
                if action_mask is not None:
                    action_mask = action_mask[keep_indices]
                agent_outputs = agent_outputs[keep_indices]
                processed_requests = [processed_requests[i] for i in keep_indices.tolist()]
            self.rollout_buffer.write_actions(traj_indices, agent_outputs, action_mask=action_mask)
            # Always signal readiness to unblock RolloutWorkers
            for traj_idx in traj_indices.tolist():
                self.rollout_buffer.set_action_ready(int(traj_idx), self.policy_name)

        # Sync
        with Timer() as t_sync:
            if time.time() - self.last_sync_time > self.sync_weights_interval:
                self._sync_weights()

        # Update adaptive controller if enabled
        if self.adaptive_mode and self._adaptive_controller is not None and batch_stats is not None:
            adaptive_state = self._adaptive_controller.update(batch_stats)
            
            # Store adaptive state for reporting (these are instant values, not accumulated)
            self._last_adaptive_state = adaptive_state

        # Profiling
        t_total = t_fetch.elapsed + t_infer.elapsed + t_sync.elapsed
        self.infer_profile['infer_batch_size'] += len(processed_requests)
        self.infer_profile['time_actor_total'] += t_total
        self.infer_profile['time_actor_fetch'] += t_fetch.elapsed
        self.infer_profile['time_actor_infer'] += t_infer.elapsed
        self.infer_profile['time_actor_sync'] += t_sync.elapsed
        self.infer_profile['ratio_actor_fetch'] += t_fetch.elapsed / t_total
        self.infer_profile['ratio_actor_sync'] += t_sync.elapsed / t_total
        self.infer_profile_count += 1
        if time.time() - self.last_profile_time > 2.0:
            self._report_profile()

    def _sync_weights(self):
        """Synchronize weights from shared memory."""
        current_version = self._shared_weights.version
        if current_version > self._local_weight_version:
            self._local_weight_version = self._shared_weights.load_weights(self.agent.model)
            self.last_sync_time = time.time()

    def _build_action_mask(self, agent_outputs, player_ids_list):
        if not player_ids_list or all(player_ids is None for player_ids in player_ids_list):
            return None
        action = agent_outputs.get('action')
        if action is None or action.ndim < 2:
            self.logger.warning(
                f'[{self._worker_name}] Action tensor has no agent dimension; '
                f'skip mask for policy={self.policy_name}'
            )
            return None
        batch_size = action.shape[0]
        num_players = action.shape[1]
        mask = torch.zeros((batch_size, num_players), dtype=torch.bool, device=action.device)
        for i, player_ids in enumerate(player_ids_list):
            if player_ids is None:
                mask[i, :] = True
                continue
            for pid in player_ids:
                if 0 <= pid < num_players:
                    mask[i, pid] = True
        return mask

    def _report_profile(self):
        # Report accumulated profiling metrics (averaged)
        for key, value in self.infer_profile.items():
            self.report(
                tag='System',
                key=key,
                value=value / max(1, self.infer_profile_count),
                agg_method='mean',
            )
            self.infer_profile[key] = 0.0
        
        # Report adaptive metrics (instant values, not averaged)
        if self.adaptive_mode and self._last_adaptive_state is not None:
            for key, value in self._last_adaptive_state.items():
                self.report(
                    tag='System',
                    key=key,
                    value=value,
                    agg_method='mean',
                )
        
        self.infer_profile_count = 0
        self.last_profile_time = time.time()


class InferenceWorkerPool(WorkerPool):
    """
    Pool of inference workers for distributed inference.

    Manages multiple inference workers and provides a simple interface
    for submitting inference requests.
    
    Supports adaptive batching mode which automatically tunes parameters
    based on runtime request arrival patterns.
    """
    worker_cls = InferenceWorker

    def __init__(
            self,
            num_workers: int,
            agent: BRLAgent,
            shared_weights: SharedModelWeights,
            rollout_buffer: RolloutBuffer,
            inference_batch_size: int,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            policy_name: str = 'default',
            # Dynamic batching parameters
            max_wait_time: float = 0.025,
            min_batch_ratio: float = 0.33,
            sync_weights_interval: float = 0.0,
            # Adaptive batching parameters
            adaptive_mode: bool = False,
            adaptive_config: Optional[AdaptiveBatchConfig] = None,
    ):
        self._shutdown_event = mp.Event()
        if adaptive_mode:
            if adaptive_config is None:
                adaptive_config = AdaptiveBatchConfig(
                    initial_wait_time=max_wait_time,
                    initial_min_batch_ratio=min_batch_ratio,
                    num_workers=max(1, num_workers),
                )
            else:
                adaptive_config = replace(
                    adaptive_config,
                    num_workers=max(1, num_workers),
                )
        super().__init__(
            num_workers,
            agent=agent,
            shared_weights=shared_weights,
            rollout_buffer=rollout_buffer,
            inference_batch_size=inference_batch_size,
            report_queue=report_queue,
            shared_metrics=shared_metrics,
            policy_name=policy_name,
            max_wait_time=max_wait_time,
            min_batch_ratio=min_batch_ratio,
            sync_weights_interval=sync_weights_interval,
            adaptive_mode=adaptive_mode,
            adaptive_config=adaptive_config,
        )
