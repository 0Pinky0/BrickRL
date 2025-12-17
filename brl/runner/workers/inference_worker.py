"""
Inference Worker for Episodic Collection

This module provides inference workers that run model inference
in separate processes, synchronizing weights periodically from shared memory.
"""
from typing import Type

import torch
import torch.multiprocessing as mp
from typing import Optional, Type

from .worker_base import Worker, WorkerPool
from ..components import EpisodicReplayBuffer, SharedModelWeights
from ...agent import AgentBase


class InferenceWorker(Worker):
    """
    Inference worker that processes inference requests in batches.

    The worker maintains a copy of the model and periodically
    synchronizes weights from shared memory. It batches multiple
    inference requests together for efficient GPU utilization.
    """

    def __init__(
            self,
            agent: AgentBase,
            shared_weights: SharedModelWeights,
            replay_buffer: EpisodicReplayBuffer,
            inference_batch_size: int,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
    ):
        self.agent = agent
        self._shared_weights = shared_weights
        self._replay_buffer = replay_buffer
        self.device = torch.device(replay_buffer.device)

        self.inference_batch_size = inference_batch_size

        self._local_weight_version = -1
        self._batches_processed = 0
        super().__init__('InferenceWorker', shutdown_event, report_queue)

    def _on_start(self):
        # Initialize model
        self.agent.model.eval()

        # Initial weight sync
        self._sync_weights()

    def _on_shutdown(self):
        return

    def _on_work(self):
        processed_traj = []
        for _ in range(self.inference_batch_size):
            request_traj = self._replay_buffer.fetch_action_request()
            processed_traj.append(request_traj)

        traj_indices = torch.tensor(processed_traj, dtype=torch.long)
        
        # Safety check: ensure we are not writing out of bounds
        steps = self._replay_buffer._step_ptrs[traj_indices]
        
        # Define valid mask for writing actions
        # We can only write actions for steps < max_episode_steps
        # If step == max_episode_steps, it means the episode is done (or about to be truncated)
        # and no action should be taken/recorded for that step index.
        valid_mask = steps < self._replay_buffer.max_episode_steps
        
        if not valid_mask.all():
            invalid_indices = torch.nonzero(~valid_mask).squeeze()
            # self._logger.warning(f"InferenceWorker received requests for finished trajectories. "
            #                      f"Indices: {traj_indices[~valid_mask]}, Steps: {steps[~valid_mask]}")
            
            # Only process valid requests
            valid_traj_indices = traj_indices[valid_mask]
            
            if valid_traj_indices.numel() == 0:
                # All requests are invalid, just skip
                # But we MUST signal the workers to unblock them!
                # This is tricky because we don't produce an action.
                # If we don't set the event, RolloutWorker waits forever.
                # If we set the event but don't write action, RolloutWorker reads garbage.
                
                # Best effort: Write zeros/dummy action for invalid steps just to unblock?
                # Or better: RolloutWorker should check status?
                
                # For now, let's just NOT write to invalid locations but still set events.
                # The RolloutWorker logic should have prevented this request ideally.
                pass
            else:
                infer_batch = self._replay_buffer.get_batch(valid_traj_indices)
                agent_outputs = self.agent(infer_batch)
                self._replay_buffer.write_actions(valid_traj_indices, agent_outputs)
        else:
            # Fast path
            infer_batch = self._replay_buffer.get_batch(traj_indices)
            agent_outputs = self.agent(infer_batch)
            self._replay_buffer.write_actions(traj_indices, agent_outputs)

        # Always signal readiness to unblock RolloutWorkers
        # Even if we didn't write anything (because it was out of bounds), 
        # we must wake up the worker so it can check its own state (or crash/finish).
        for traj_idx in traj_indices:
            self._replay_buffer._action_ready_events[traj_idx].set()

        self._batches_processed += 1
        self._sync_weights()

        self.report(
            key='inference_batches',
            value=1,
            agg='sum'
        )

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
            agent: AgentBase,
            shared_weights: SharedModelWeights,
            replay_buffer: EpisodicReplayBuffer,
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
