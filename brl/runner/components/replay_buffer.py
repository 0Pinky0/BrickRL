"""
Shared Memory Replay Buffer for Sample Collection

This module provides a shared-memory replay buffer using PyTorch TensorDict
for efficient multi-process communication in RL training.
"""

from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp
from tensordict import TensorDict


class TrajectoryReplayBuffer:
    """
    Replay buffer that stores sample in form of trajectories.
    Storage is based on Torch TensorDict.

    BRL provide fix-length, sequential sample definitions,
    which is helpful for calculations like lambda return or rnn burn-in.
    It is possible to recover dqn-styled single transition storage by setting `trace_len = 1`

    Buffer shape: [replay_size, sequence_length + 1, ...]
    The +1 accounts for storing the final observation.
    """

    def __init__(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
            capacity: int,
            sequence_length: int,
            device: torch.device,
    ):
        """
        :param data_spec: Dictionary with a single step data, indicating keys and data shapes to be stored.
        :param capacity: Number of trajectories to store in buffer.
        :param sequence_length: Length of a trajectory.
        :param device: Torch device to use.
        """
        self.capacity = capacity
        self.sequence_length = sequence_length
        self.device = device
        self._buffer = self._create_buffer(data_spec)

    def _create_buffer(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
    ) -> TensorDict:
        """
        Create the TensorDict buffer structure.
        Note that there will be an extra timestep, to store possibly needed state for value bootstrapping.
        """
        buffer = (
            TensorDict(data_spec)
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(self.capacity, self.sequence_length + 1)
            .clone()
            .to(self.device)
        )
        return buffer

    @property
    def buffer(self) -> TensorDict:
        """Access the underlying TensorDict buffer."""
        return self._buffer


class SharedIPCBuffer(TrajectoryReplayBuffer):
    """
    Shared IPC replay buffer for efficient communication between workers.
    Contains specific functions for BRL workflow.

    The buffer stores episodic trajectories with a fixed maximum length.
    Each trajectory has a 'valid' mask to indicate which frames are valid
    (before environment termination/truncation).
    """

    def __init__(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
            capacity: int,
            sequence_length: int,
            pin_memory: bool = True,
    ):
        super().__init__(
            data_spec=data_spec,
            capacity=capacity,
            sequence_length=sequence_length,
            device=torch.device('cpu'),
        )
        # Metadata tensors for coordination
        self._step_ptrs = torch.zeros(self.capacity, dtype=torch.long)
        self._free_trajectories_queue = mp.Queue()
        self._ready_trajectories_queue = mp.Queue()
        self._action_request_queue = mp.Queue()
        self._action_ready_events = [mp.Event() for _ in range(self.capacity)]

        # Move to shared memory
        for traj_id in range(self.capacity):
            self._free_trajectories_queue.put(traj_id)
        if pin_memory:
            self.buffer.pin_memory()
        self.buffer.share_memory_()
        self._step_ptrs.share_memory_()

    def reset_trajectory(self, traj_idx):
        """Request and reset a trajectory from the underlying buffer."""
        self._step_ptrs[traj_idx] = 0
        self._buffer[traj_idx].zero_()
        return traj_idx

    def request_trajectory(self):
        """Request and reset a trajectory from the underlying buffer."""
        traj_idx = self._free_trajectories_queue.get()
        self.reset_trajectory(traj_idx)
        return traj_idx

    def yield_trajectory(self, traj_idx: int):
        """Mark a trajectory's episode as complete."""
        self._ready_trajectories_queue.put(traj_idx)
        return self.request_trajectory()

    def request_action(self, traj_idx: int):
        """Request an action from underlying buffer."""
        self._action_request_queue.put(traj_idx)
        self._action_ready_events[traj_idx].wait()

        action = self._buffer['action'][traj_idx, self._step_ptrs[traj_idx].item()]
        self._step_ptrs[traj_idx] += 1

        self._action_ready_events[traj_idx].clear()
        return action.cpu().tolist()

    def fetch_action_request(self, block: bool = True, timeout: float | None = None):
        """Fetch one pending action request.

        Args:
            block: Whether to block waiting for a request.
            timeout: Optional timeout (in seconds) when blocking is enabled.
        """
        return self._action_request_queue.get(block=block, timeout=timeout)

    def fetch_available_trajectory(self, block: bool = True, timeout: float | None = None):
        return self._ready_trajectories_queue.get(block=block, timeout=timeout)

    def release_trajectories(self, traj_indices: torch.Tensor):
        for traj_idx in traj_indices:
            self._free_trajectories_queue.put(traj_idx, block=False)

    def write_actions(
            self,
            traj_indices: torch.Tensor,
            actions: TensorDict,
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
        # Events are set by the caller (InferenceWorker) now to handle partial batches logic
        # for traj_idx in traj_indices:
        #     self._action_ready_events[traj_idx].set()

    def write_transition(
            self,
            traj_idx: int,
            worker_id: int,
            observation: Any,
            reward: float = 0.0,
            terminated: bool = False,
            truncated: bool = False,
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
        # Init traj index if not available
        if traj_idx < 0:
            traj_idx = self.request_trajectory()

        step = self._step_ptrs[traj_idx].item()
        # Write transition data (for non-initial steps)
        if step > 0:
            prev_step = step - 1
            self._buffer['reward'][traj_idx, prev_step] = reward
            self._buffer['terminated'][traj_idx, prev_step] = terminated
            self._buffer['truncated'][traj_idx, prev_step] = truncated

        # Write observation of next step
        if isinstance(observation, np.ndarray):
            observation = torch.from_numpy(observation)
        self._buffer['observation'][traj_idx, step] = observation
        self._buffer['valid'][traj_idx, step] = not (terminated or truncated)  # truncated obs cannot be learned
        self._buffer['worker_id'][traj_idx, step] = worker_id
        if step == self.sequence_length:
            # This is the last frame of current sequence
            # We should free it and allocate a new sequence
            # TODO: move current sequence's tail to the head of new sequence
            traj_idx = self.reset_trajectory(traj_idx) if worker_id < 0 else self.yield_trajectory(traj_idx)
            self._buffer['observation'][traj_idx, 0] = observation
            self._buffer['valid'][traj_idx, 0] = not (terminated or truncated)
            self._buffer['worker_id'][traj_idx, 0] = worker_id
        return traj_idx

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


class LearnerReplayBuffer(TrajectoryReplayBuffer):
    """
    Replay buffer for learners.
    """

    def __init__(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
            capacity: int,
            sequence_length: int,
            device: torch.device,
            memmap: bool = False,
    ):
        super().__init__(
            data_spec=data_spec,
            capacity=capacity,
            sequence_length=sequence_length,
            device=device,
        )
        self._cur_size = 0
        self._cursor = torch.zeros((), dtype=torch.long)

    def __len__(self):
        return self._cur_size

    def reset(self):
        self._buffer.zero_()
        self._cur_size = 0
        self._cursor = torch.zeros((), dtype=torch.long)

    def insert(self, trajectories: TensorDict):
        # TODO: Batched circular insert
        num_trajectories = len(trajectories)
        if self._cur_size < self.capacity:
            self._cur_size += num_trajectories
        self.buffer[self._cursor:self._cursor + num_trajectories] = trajectories
        self._cursor = (self._cursor + num_trajectories) % self.capacity

    def sample(self, batch_size: int):
        index = torch.randint(
            0,
            self._cur_size,
            (batch_size,),
            device=getattr(self, 'device', None),
        )
        train_batch = self.buffer[index]
        return train_batch
