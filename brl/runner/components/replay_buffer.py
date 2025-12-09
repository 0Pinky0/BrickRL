"""
Shared Memory Replay Buffer for Episodic Collection

This module provides a shared-memory replay buffer using PyTorch TensorDict
for efficient multi-process communication in RL training.
"""

import torch
import torch.multiprocessing as mp
from torch import nn
from tensordict import TensorDict
from typing import Optional, Tuple, Dict, Any, Callable
from gymnasium import Env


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
        self._step_ptrs = torch.zeros(
            self.num_trajectories, dtype=torch.long
        )
        self._episode_done = torch.zeros(
            self.num_trajectories, dtype=torch.bool
        )
        self._ready_for_learn = torch.zeros(
            self.num_trajectories, dtype=torch.bool
        )
        self._trajectory_lock = [mp.Lock() for _ in range(self.num_trajectories)]
        self._free_trajectories_queue = mp.Queue()
        self._ready_trajectories_queue = mp.Queue()

        # Move to shared memory
        self._buffer.share_memory_()
        self._step_ptrs.share_memory_()
        self._episode_done.share_memory_()
        self._ready_for_learn.share_memory_()

    def _create_buffer(
            self,
            dummy_obs: Any,
            dummy_action: Any,
    ) -> TensorDict:
        """Create the TensorDict buffer structure."""
        T = self.num_trajectories
        N = self.max_episode_steps

        # Create base entry TensorDict
        base_entry = TensorDict(
            {
                'observation': dummy_obs,
                'action': dummy_action,
                'reward': torch.zeros((), dtype=torch.float32),
                'terminated': torch.zeros((), dtype=torch.bool),
                'truncated': torch.zeros((), dtype=torch.bool),
                'valid': torch.zeros((), dtype=torch.bool),
            },
        )

        # Expand to full buffer shape: [num_trajectories, max_steps + 1]
        buffer = (
            base_entry
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(T, N + 1)
            .clone()
            .to(self.device)
        )

        # Initialize valid mask to False (will be set during rollout)
        buffer['valid'].fill_(False)

        return buffer

    @property
    def buffer(self) -> TensorDict:
        """Access the underlying TensorDict buffer."""
        return self._buffer

    def reset_trajectory(self, traj_idx: int):
        """Reset a trajectory for new episode collection."""
        with self._trajectory_lock[traj_idx]:
            self._step_ptrs[traj_idx] = 0
            self._episode_done[traj_idx] = False
            self._ready_for_learn[traj_idx] = False
            self._buffer['valid'][traj_idx].fill_(False)

    def write_step(
            self,
            traj_idx: int,
            observation: Any,
            action: Optional[Any] = None,
            reward: float = 0.0,
            terminated: bool = False,
            truncated: bool = False,
    ):
        """
        Write a single step to the buffer.

        Args:
            traj_idx: Trajectory index to write to
            observation: Current observation
            action: Action taken (None for initial observation)
            reward: Reward received
            terminated: Environment terminated flag
            truncated: Environment truncated flag
        """
        step = self._step_ptrs[traj_idx].item()

        # Write observation
        self._buffer['observation'][traj_idx, step] = observation
        self._buffer['valid'][traj_idx, step] = True

        # Write transition data (for non-initial steps)
        if action is not None and step > 0:
            prev_step = step - 1
            self._buffer['action'][traj_idx, prev_step] = action
            self._buffer['reward'][traj_idx, prev_step] = reward
            self._buffer['terminated'][traj_idx, prev_step] = terminated
            self._buffer['truncated'][traj_idx, prev_step] = truncated

    def advance_step(self, traj_idx: int):
        """Advance the step pointer for a trajectory."""
        self._step_ptrs[traj_idx] += 1

    def mark_episode_done(self, traj_idx: int):
        """Mark a trajectory's episode as complete."""
        with self._trajectory_lock[traj_idx]:
            self._episode_done[traj_idx] = True
            self._ready_for_learn[traj_idx] = True

    def get_step_ptr(self, traj_idx: int) -> int:
        """Get current step pointer for a trajectory."""
        return self._step_ptrs[traj_idx].item()

    def is_episode_done(self, traj_idx: int) -> bool:
        """Check if trajectory's episode is complete."""
        return self._episode_done[traj_idx].item()

    def is_ready_for_learn(self, traj_idx: int) -> bool:
        """Check if trajectory is ready for learning."""
        return self._ready_for_learn[traj_idx].item()

    def mark_consumed(self, traj_idx: int):
        """Mark trajectory as consumed by learner."""
        with self._trajectory_lock[traj_idx]:
            self._ready_for_learn[traj_idx] = False

    def get_trajectory(self, traj_idx: int) -> Tuple[TensorDict, int]:
        """
        Get a complete trajectory for learning.

        Returns:
            Tuple of (trajectory_data, valid_length)
        """
        valid_length = self._step_ptrs[traj_idx].item()
        trajectory = self._buffer[traj_idx, :valid_length + 1].clone()
        return trajectory, valid_length

    def get_ready_trajectories(self) -> torch.Tensor:
        """Get indices of trajectories ready for learning."""
        return torch.where(self._ready_for_learn)[0]

    def get_observation(self, traj_idx: int, step: Optional[int] = None) -> Any:
        """Get observation at current or specified step."""
        if step is None:
            step = self._step_ptrs[traj_idx].item()
        return self._buffer['observation'][traj_idx, step]

    def get_observations_batch(
            self,
            traj_indices: torch.Tensor,
    ) -> TensorDict:
        """Get current observations for multiple trajectories."""
        steps = self._step_ptrs[traj_indices]
        # Gather observations at current step for each trajectory
        observations = self._buffer['observation'][traj_indices, steps]
        return observations


class SharedModelWeights:
    """
    Shared memory model weights for multi-process inference.

    Allows the learner to update weights that inference workers
    can periodically synchronize from.
    """

    def __init__(self, model: nn.Module):
        self._state_dict = {}
        self._lock = mp.Lock()
        self._version = torch.tensor([0], dtype=torch.long)
        self._version.share_memory_()

        # Create shared memory copies of model parameters
        for name, param in model.state_dict().items():
            shared_tensor = param.clone().share_memory_()
            self._state_dict[name] = shared_tensor

    @property
    def version(self) -> int:
        """Get current weight version."""
        return self._version.item()

    def update_weights(self, model: torch.nn.Module):
        """Update shared weights from model (called by learner)."""
        with self._lock:
            for name, param in model.state_dict().items():
                self._state_dict[name].copy_(param)
            self._version += 1

    def load_weights(self, model: torch.nn.Module) -> int:
        """Load shared weights into model (called by inference workers)."""
        with self._lock:
            model.load_state_dict(self._state_dict)
            return self._version.item()

    def get_state_dict(self) -> Dict[str, torch.Tensor]:
        """Get a copy of the current state dict."""
        with self._lock:
            return {k: v.clone() for k, v in self._state_dict.items()}
