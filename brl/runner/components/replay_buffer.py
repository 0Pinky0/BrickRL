"""
Shared Memory Replay Buffer for Sample Collection

This module provides a shared-memory replay buffer using PyTorch TensorDict
for efficient multi-process communication in RL training.
"""

import os
import tempfile
from typing import Any, Optional

import numpy as np
import torch
import torch.multiprocessing as mp
from tensordict import TensorDict


class TrajectoryBuffer:
    """
    Tensor-based buffer that stores sample in form of trajectories.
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
            memmap: bool = False,
            memmap_path: Optional[str] = None,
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
        self._memmap = memmap
        self._memmap_path = memmap_path

        # Create buffer based on storage mode
        if memmap:
            if memmap_path is None:
                # 自动创建临时目录
                self._memmap_path = tempfile.mkdtemp(prefix="brickrl_memmap_")
            else:
                self._memmap_path = memmap_path
            self._buffer = self._create_memmap_buffer(data_spec, self._memmap_path)
        else:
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

    def _create_memmap_buffer(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
            path: str,
    ) -> TensorDict:
        """
        Create a memory-mapped TensorDict buffer for large-scale storage.
        Uses tensordict's memmap functionality for efficient disk-backed storage.
        """
        os.makedirs(path, exist_ok=True)

        # First create a regular buffer as template
        template = (
            TensorDict(data_spec, device='cpu')
            .unsqueeze(0)
            .unsqueeze(0)
            .expand(self.capacity, self.sequence_length + 1)
        )

        # Convert to memory-mapped storage
        buffer = template.memmap_like(prefix=path, existsok=True)
        return buffer

    @property
    def buffer(self) -> TensorDict:
        """Access the underlying TensorDict buffer."""
        return self._buffer


class RolloutBuffer(TrajectoryBuffer):
    """
    Shared IPC replay buffer for efficient communication between workers.
    Contains specific functions for BRL workflow.

    The buffer stores episodic trajectories with a fixed maximum length.
    Each trajectory has a 'valid' mask to indicate which frames are valid
    (before environment termination/truncation).
    
    RNN State Support:
    - Stores per-trajectory RNN hidden states
    - States are updated after each inference step
    - States are reset on trajectory reset
    """

    def __init__(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
            capacity: int,
            sequence_length: int,
            sequence_overlap: int = 0,
            pin_memory: bool = True,
    ):
        """
        Args:
            data_spec: Dictionary with single step data spec
            capacity: Number of concurrent trajectories
            sequence_length: Length of each trajectory
            sequence_overlap: How many steps to overlap between adjacent trajectories
            pin_memory: Whether to pin buffer memory
        """
        assert sequence_overlap < sequence_length, (f'sequence_overlap ({sequence_overlap}) cannot be '
                                                    f'greater than sequence_length ({sequence_length})')
        super().__init__(
            data_spec=data_spec,
            capacity=capacity,
            sequence_length=sequence_length + sequence_overlap,
            device=torch.device('cpu'),
            memmap=False,
            memmap_path=None,
        )
        self._sequence_overlap = sequence_overlap
        # Metadata tensors for coordination
        self.cursors = torch.zeros(self.capacity, dtype=torch.long)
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
        self.cursors.share_memory_()

    def reset_trajectory(self, traj_idx: int):
        """
        Reset a trajectory slot for reuse.
        
        Args:
            traj_idx: Trajectory index to reset
        """
        self._buffer[traj_idx].zero_()
        self.cursors[traj_idx] = self._sequence_overlap
        return traj_idx

    def request_trajectory(self):
        """Request and reset a trajectory from the underlying buffer."""
        traj_idx = self._free_trajectories_queue.get()
        self.reset_trajectory(traj_idx)
        return traj_idx

    def yield_trajectory(self, traj_idx: int):
        """Mark a trajectory's episode as complete."""
        self._ready_trajectories_queue.put(traj_idx)
        return traj_idx

    def submit_action_request(self, traj_idx: int):
        """Submit an action request without blocking."""
        self._action_request_queue.put(traj_idx)

    def is_action_ready(self, traj_idx: int) -> bool:
        """Check if an action is ready for a trajectory."""
        return self._action_ready_events[traj_idx].is_set()

    def consume_action(self, traj_idx: int):
        """Consume a ready action for a trajectory."""
        if not self._action_ready_events[traj_idx].is_set():
            raise RuntimeError(f"Action for traj {traj_idx} is not ready")
        action = self._buffer['action'][traj_idx, self.cursors[traj_idx].item()]
        self.cursors[traj_idx] += 1
        self._action_ready_events[traj_idx].clear()
        return action.cpu().tolist()

    def request_action(self, traj_idx: int):
        """Request an action from underlying buffer."""
        self.submit_action_request(traj_idx)
        self._action_ready_events[traj_idx].wait()
        return self.consume_action(traj_idx)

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
            agent_outputs: TensorDict,
    ):
        """
        Write inference outputs to buffer, including RNN states.
        
        Args:
            traj_indices: Trajectory indices to write to
            agent_outputs: TensorDict containing action and optionally "next_state" dict
        """
        step = self.cursors[traj_indices]
        keys = [k for k in agent_outputs.keys() if k in self._buffer.keys() and k != 'next']
        if keys:
            self._buffer[traj_indices, step] = agent_outputs.select(*keys)

        next_states = agent_outputs.get('next', None)
        if next_states is not None:
            keys = [k for k in next_states.keys() if k in self._buffer.keys()]
            if keys:
                self._buffer[traj_indices, step + 1] = next_states.select(*keys)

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
        Write an environment transition into the buffer.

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

        step = self.cursors[traj_idx].item()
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
        if step == self.sequence_length and not (terminated or truncated):
            # This is the last frame of current sequence
            # We should free it and allocate a new sequence
            overlap_len = self._sequence_overlap + 1  # one more available step
            if worker_id >= 0:
                new_traj_idx = self.request_trajectory()
                self._buffer[new_traj_idx, :overlap_len] = self._buffer[traj_idx, -overlap_len:]
                self.yield_trajectory(traj_idx)
                traj_idx = new_traj_idx
            else:
                # For evaluators, keep working on original trajectory
                last_sample = self._buffer[traj_idx, -1].clone()
                self._buffer[traj_idx].zero_()
                self.cursors[traj_idx] = 0
                self._buffer[traj_idx, 0] = last_sample
        return traj_idx

    def get_batch(
            self,
            traj_indices: torch.Tensor,
    ) -> TensorDict:
        """
        Get current observations and RNN states from multiple trajectories.
        
        Args:
            traj_indices: Trajectory indices to fetch
            
        Returns:
            TensorDict with observations and RNN states (under "rnn_state/<name>" keys)
        """
        steps = self.cursors[traj_indices]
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


class ReplayBuffer(TrajectoryBuffer):
    """
    Replay buffer for learners with support for:
    - Memory-mapped storage for large buffers (memmap mode)
    - Pre-fetching for reduced sampling latency
    - Checkpoint save/load for persistence
    """

    def __init__(
            self,
            data_spec: dict[str, torch.Tensor | np.ndarray],
            capacity: int,
            sequence_length: int,
            device: torch.device,
            memmap: bool = False,
            memmap_path: Optional[str] = None,
    ):
        """
        Args:
            data_spec: Dictionary with single step data spec
            capacity: Number of trajectories to store
            sequence_length: Length of each trajectory
            device: Target device for sampled data
            memmap: If True, use memory-mapped storage for large buffers
            memmap_path: Path for memmap storage (required if memmap=True)
        """
        super().__init__(
            data_spec=data_spec,
            capacity=capacity,
            sequence_length=sequence_length,
            device=device,
            memmap=memmap,
            memmap_path=memmap_path,
        )
        self._cur_size = 0
        self._cursor = torch.zeros((), dtype=torch.long)

    @property
    def storage_device(self) -> torch.device:
        return torch.device('cpu') if self._memmap else self.device

    @property
    def sampler_device(self) -> torch.device:
        return self.device

    def __len__(self):
        return self._cur_size

    def reset(self):
        """Reset buffer to empty state."""
        self._buffer.zero_()
        self._cur_size = 0
        self._cursor = torch.zeros((), dtype=torch.long)

    def insert(self, trajectories: TensorDict):
        """Insert trajectories into buffer with circular write."""
        num_trajectories = len(trajectories)
        cursor = self._cursor.item()

        # Handle wrap-around
        end_idx = cursor + num_trajectories
        if end_idx <= self.capacity:
            self._buffer[cursor:end_idx] = trajectories
        else:
            # Split insertion for wrap-around
            first_part = self.capacity - cursor
            self._buffer[cursor:self.capacity] = trajectories[:first_part]
            self._buffer[0:num_trajectories - first_part] = trajectories[first_part:]

        # Update cursor and size
        self._cursor = torch.tensor((cursor + num_trajectories) % self.capacity)
        self._cur_size = min(self._cur_size + num_trajectories, self.capacity)

    def sample(self, batch_size: int) -> TensorDict:
        if self._cur_size == 0:
            raise RuntimeError("Cannot sample from empty buffer")

        # 1. 确定索引方式
        # On-Policy 全量采样模式
        if batch_size >= self._cur_size:  # 容错：如果请求大于当前量，也只返回当前量
            # 使用 slice 获取 View，零开销
            batch_view = self._buffer[:self._cur_size]
        else:
            # Off-Policy 随机采样模式
            index = torch.randint(
                0,
                self._cur_size,
                (batch_size,),
                device=self._buffer.device  # 索引和buffer同设备，避免跨设备索引
            )
            # Advanced Indexing 自动创建 Copy，无需额外 clone
            batch_view = self._buffer[index]

        # 2. 数据传输 (这是唯一的 Copy/Clone 发生点)
        if self.device.type != 'cpu':
            # 跨设备传输：.to() 会自动 copy，不需要先 clone()
            # 如果 batch_view 是 View (slice)，这里会读取源数据并传到 GPU
            # 如果 batch_view 是 Copy (randint)，这里会再次 copy 到 GPU
            train_batch = batch_view.to(self.device, non_blocking=True)
        else:
            # 同设备：
            # 如果是 slice (View)，我们需要 clone 以防后续修改影响 Buffer
            # 如果是 randint (Copy)，我们不需要 clone
            if isinstance(batch_view, TensorDict) and batch_view.is_shared():
                # 共享内存通常需要 clone 以防修改
                train_batch = batch_view.clone()
            elif batch_size >= self._cur_size:
                # Slice case: View -> Copy
                train_batch = batch_view.clone()
            else:
                # Randint case: 已经是 Copy 了
                train_batch = batch_view

        return train_batch
