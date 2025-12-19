"""
Shared Memory Replay Buffer for Episodic Collection

This module provides a shared-memory replay buffer using PyTorch TensorDict
for efficient multi-process communication in RL training.
"""

from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.multiprocessing as mp
from gymnasium import Env
from tensordict import TensorDict


class EpisodicReplayBuffer:
    """
    Memory-shared replay buffer using TensorDict.

    The buffer stores episodic trajectories with a fixed maximum length.
    Each trajectory has a 'valid' mask to indicate which frames are valid
    (before environment termination/truncation).

    Buffer shape: [num_trajectories, max_episode_steps + 1, ...]
    The +1 accounts for storing the final observation.

    Memory layout:
        - observation: [T, N+1, ...] observations
        - action: [T, N, ...] actions taken
        - reward: [T, N] rewards received
        - terminated: [T, N] termination flags
        - truncated: [T, N] truncation flags
        - valid: [T, N+1] validity mask (1 = valid, 0 = padding)
        - step_ptr: [T] current step pointer for each trajectory
        - episode_done: [T] whether episode collection is complete
        - ready_for_learn: [T] whether trajectory is ready for learning
    """

    def __init__(
            self,
            env_creator: Callable[[], Env],
            num_trajectories: int,
            max_episode_steps: int,
            device: torch.device,
    ):
        self.num_trajectories = num_trajectories
        self.max_episode_steps = max_episode_steps
        self.device = device

        # Create dummy env to get observation/action specs
        dummy_env = env_creator()
        dummy_obs = dummy_env.observation_space.sample()
        dummy_action = dummy_env.action_space.sample()
        dummy_env.close()
        del dummy_env

        # Build buffer structure
        self._buffer = self._create_buffer(dummy_obs, dummy_action)
        # Metadata tensors for coordination
        self._step_ptrs = torch.zeros(self.num_trajectories, dtype=torch.long)
        self._free_trajectories_queue = mp.Queue()
        self._ready_trajectories_queue = mp.Queue()
        self._action_request_queue = mp.Queue()
        self._action_ready_events = [mp.Event() for _ in range(self.num_trajectories)]

        # Move to shared memory
        for traj_id in range(self.num_trajectories):
            self._free_trajectories_queue.put(traj_id)
        if not self._buffer.is_cuda:
            self._buffer.pin_memory()
            self._buffer.share_memory_()
        self._step_ptrs.share_memory_()

    def _create_buffer(
            self,
            dummy_obs: Any,
            dummy_action: Any,
    ) -> TensorDict:
        """Create the TensorDict buffer structure."""
        T = self.num_trajectories
        N = self.max_episode_steps
        # Create base entry TensorDict
        base_entry = TensorDict({
            'observation': dummy_obs,
            'action': dummy_action,
            'action_probs': torch.zeros((), dtype=torch.float32),
            'reward': torch.zeros((), dtype=torch.float32),
            'terminated': torch.zeros((), dtype=torch.bool),
            'truncated': torch.zeros((), dtype=torch.bool),
            'valid': torch.zeros((), dtype=torch.bool),
        })
        # Expand to full buffer shape: [num_trajectories, max_steps + 1]
        buffer = (
            base_entry
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(T, N + 1)
            .clone()
            .to(self.device)
        )
        return buffer

    @property
    def buffer(self) -> TensorDict:
        """Access the underlying TensorDict buffer."""
        return self._buffer

    def request_trajectory(self):
        """Request and reset a trajectory from the underlying buffer."""
        traj_idx = self._free_trajectories_queue.get()
        self._step_ptrs[traj_idx] = 0
        self._buffer[traj_idx].zero_()
        return traj_idx

    def yield_trajectory(self, traj_idx: int):
        """Mark a trajectory's episode as complete."""
        self._ready_trajectories_queue.put(traj_idx)

    def request_action(self, traj_idx: int):
        """Request an action from underlying buffer."""
        self._action_request_queue.put(traj_idx)
        self._action_ready_events[traj_idx].wait()

        action = self._buffer['action'][traj_idx, self._step_ptrs[traj_idx].item()]
        self._step_ptrs[traj_idx] += 1

        self._action_ready_events[traj_idx].clear()
        return action.cpu().tolist()

    def fetch_action_request(self):
        return self._action_request_queue.get()

    def fetch_available_trajectory(self):
        return self._ready_trajectories_queue.get()

    def release_trajectories(self, traj_indices: torch.Tensor):
        for traj_idx in traj_indices:
            self._free_trajectories_queue.put(traj_idx)

    def write_actions(
            self,
            traj_indices: torch.Tensor,
            actions: dict[str, torch.Tensor] | TensorDict,
    ):
        """Write an action to the underlying buffer."""
        step = self._step_ptrs[traj_indices]

        # Use __setitem__ directly to update the buffer in-place.
        # self._buffer[indices] returns a copy (due to advanced indexing),
        # so .update_() would only modify that copy.
        # Select only keys present in buffer to avoid mismatch errors
        keys = [k for k in actions.keys() if k in self._buffer.keys()]
        if keys:
            self._buffer[traj_indices, step] = actions.select(*keys)
        buf = self._buffer[traj_indices, step]
        # Events are set by the caller (InferenceWorker) now to handle partial batches logic
        # for traj_idx in traj_indices:
        #     self._action_ready_events[traj_idx].set()

    def write_transition(
            self,
            traj_idx: int,
            observation: Any,
            reward: float = 0.0,
            terminated: bool = False,
            truncated: bool = False,
            valid: bool = True,
    ):
        """
        Write a single step to the buffer.

        Args:
            traj_idx: Trajectory index to write to
            observation: Next observation
            reward: Reward received
            terminated: Environment terminated flag
            truncated: Environment truncated flag
        """
        step = self._step_ptrs[traj_idx].item()

        # Sanity check for index
        if step > self.max_episode_steps:
            # Should normally not happen if rollout worker checks terminated | truncated
            # But let's protect against writing out of bounds
            return

        # Write observation
        if isinstance(observation, np.ndarray):
            observation = torch.from_numpy(observation).to(self.device)
        self._buffer['observation'][traj_idx, step] = observation
        self._buffer['valid'][traj_idx, step] = valid

        # Write transition data (for non-initial steps)
        if step > 0:
            prev_step = step - 1
            self._buffer['reward'][traj_idx, prev_step] = reward
            self._buffer['terminated'][traj_idx, prev_step] = terminated
            self._buffer['truncated'][traj_idx, prev_step] = truncated

    def get_batch(
            self,
            traj_indices: torch.Tensor,
    ) -> TensorDict:
        """Get current observations from multiple trajectories."""
        steps = self._step_ptrs[traj_indices]
        # Gather info at current step for each trajectory
        batch = self._buffer[traj_indices, steps]
        return batch

    def get_trajectories(
            self,
            traj_indices: torch.Tensor,
    ) -> TensorDict:
        """Get multiple trajectories."""
        trajectories = self._buffer[traj_indices]
        return trajectories
