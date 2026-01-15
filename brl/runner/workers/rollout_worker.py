"""
Rollout Workers for Environment Sampling

This module provides rollout workers that interact with environments
and collect experience data for training.

Supports both single-buffered and double-buffered sampling strategies.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable, Type, List, Any

import gymnasium as gym
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from ..components.replay_buffer import RolloutBuffer
from ..components import SharedMetrics


class RolloutState(Enum):
    """State of a rollout split."""
    IDLE = 0  # Not started or completed
    WAITING_ACTION = 1  # Waiting for inference result
    READY_TO_STEP = 2  # Has action, ready to step environment
    EPISODE_DONE = 3  # Episode finished, needs reset


@dataclass
class SplitState:
    """
    State for a single environment split in double-buffered sampling.
    
    Each split maintains its own environment instance and rollout state,
    allowing concurrent execution while one waits for inference.
    """
    split_idx: int
    env: Optional[gym.Env] = None
    traj_id: int = -1
    state: RolloutState = RolloutState.IDLE

    # Episode tracking
    observation: Any = None
    cur_step: int = 0
    episode_return: float = 0.0
    last_info: dict = field(default_factory=dict)

    # For tracking if action is ready
    action_requested: bool = False


class RolloutWorker(Worker):
    """
    Basic rollout worker that runs a single environment.
    Uses blocking action requests - simple but may have higher latency.
    """

    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            replay_buffer: RolloutBuffer,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
    ):
        super().__init__('RolloutWorker', shutdown_event, report_queue, shared_metrics)
        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self._replay_buffer = replay_buffer

        self._traj_id = -1
        self._env: Optional[gym.Env] = None

    def _on_start(self):
        self.allocate_resource(niceness=12, bind_cpu=True, reverse=False)
        self._env = self._env_creator()

    def _on_shutdown(self):
        self._env.close()

    def _on_work(self):
        # Request available trajectory
        observation, info = self._env.reset()
        self._traj_id = self._replay_buffer.write_transition(self._traj_id, self.worker_id, observation)
        # Define Env Loop Variants
        done = False
        cur_step = 0
        episode_return = 0.0
        # Begin Env Loop
        while not done:
            # Advance Environment Step
            action = self._replay_buffer.request_action(self._traj_id)
            observation, reward, terminated, truncated, info = self._env.step(action)
            self._traj_id = self._replay_buffer.write_transition(
                self._traj_id,
                self.worker_id,
                observation,
                reward,
                terminated,
                truncated,
            )
            # Cumulate Variants
            cur_step += 1
            episode_return += reward
            # Judge if done
            done = terminated | truncated
        self._replay_buffer.yield_trajectory(self._traj_id)
        self._traj_id = -1
        self.advance_step(
            step_count=cur_step,
            step_type='env_step',
        )
        self.advance_step(
            step_count=1,
            step_type='episode_num',
        )
        self.report(
            tag='Rollout',
            key='episode_length',
            value=cur_step,
            step_type='env_step',
            agg_method='mean',
        )
        self.report(
            tag='Rollout',
            key='episode_return',
            value=episode_return,
            step_type='env_step',
            agg_method='mean',
        )
        extras = info.get('extras', {})
        for key, value in extras.items():
            self.report(
                tag='Rollout',
                key=key,
                value=value,
                step_type='env_step',
                agg_method='mean',
            )


class DoubleBufferedRolloutWorker(Worker):
    """
    Double-buffered rollout worker inspired by sample-factory.
    
    Manages multiple environment "splits" that can run concurrently:
    - While one split waits for inference results, another can step its environment
    - This hides inference latency and improves throughput
    
    Key concepts:
    - num_splits: Number of environment instances per worker (default=2 for double-buffering)
    - Each split has its own trajectory buffer and state
    - Non-blocking action checks allow switching between splits
    
    Workflow:
    1. All splits start by requesting initial observations
    2. When a split has an action ready, it steps the environment
    3. If no action is ready, check the next split
    4. Continue round-robin until all splits complete their episodes
    """

    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            replay_buffer: RolloutBuffer,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
            num_splits: int = 2,
    ):
        """
        Args:
            env_creator: Factory function to create environment instances
            replay_buffer: Shared buffer for trajectory data
            shutdown_event: Event to signal shutdown
            report_queue: Queue for reporting metrics
            shared_metrics: Shared memory metrics storage
            env_kwargs: Additional kwargs passed to env_creator
            num_splits: Number of environment splits (2 = double-buffering)
        """
        super().__init__('DoubleBufferedRolloutWorker', shutdown_event, report_queue, shared_metrics)
        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self._replay_buffer = replay_buffer
        self._num_splits = num_splits

        # Will be initialized in _on_start
        self._splits: List[SplitState] = []
        self._current_split_idx = 0

    def _on_start(self):
        """Initialize all environment splits."""
        for split_idx in range(self._num_splits):
            env = self._env_creator()
            split = SplitState(
                split_idx=split_idx,
                env=env,
                traj_id=-1,
                state=RolloutState.IDLE,
            )
            self._splits.append(split)

    def _on_shutdown(self):
        """Close all environment instances."""
        for split in self._splits:
            if split.env is not None:
                split.env.close()

    def _reset_split(self, split: SplitState):
        """Reset a split's environment and prepare for new episode."""
        observation, info = split.env.reset()
        split.observation = observation
        split.cur_step = 0
        split.episode_return = 0.0
        split.last_info = info

        # Write initial observation and request action
        split.traj_id = self._replay_buffer.write_transition(
            split.traj_id,
            self.worker_id,
            observation
        )
        self._request_action_for_split(split)
        split.state = RolloutState.WAITING_ACTION

    def _request_action_for_split(self, split: SplitState):
        """
        Send action request for a split (non-blocking on the request side).
        The action will be fetched later via check.
        """
        self._replay_buffer._action_request_queue.put(split.traj_id)
        split.action_requested = True

    def _check_action_ready(self, split: SplitState) -> bool:
        """
        Check if action is ready for a split (non-blocking).
        
        Returns:
            True if action is ready, False otherwise
        """
        if not split.action_requested:
            return False

        # Non-blocking check if action is ready
        event = self._replay_buffer._action_ready_events[split.traj_id]
        if event.is_set():
            return True
        return False

    def _get_action_for_split(self, split: SplitState):
        """
        Get the action for a split (assumes action is ready).
        
        Returns:
            The action to execute
        """
        traj_id = split.traj_id
        step_ptr = self._replay_buffer.cursors[traj_id].item()
        action = self._replay_buffer._buffer['action'][traj_id, step_ptr]
        self._replay_buffer.cursors[traj_id] += 1

        # Clear the event and reset flag
        self._replay_buffer._action_ready_events[traj_id].clear()
        split.action_requested = False

        return action.cpu().tolist()

    def _step_split(self, split: SplitState):
        """
        Execute one environment step for a split.
        
        Returns:
            True if episode is done, False otherwise
        """
        action = self._get_action_for_split(split)
        observation, reward, terminated, truncated, info = split.env.step(action)

        # Write transition
        split.traj_id = self._replay_buffer.write_transition(
            split.traj_id,
            self.worker_id,
            observation,
            reward,
            terminated,
            truncated,
        )

        # Update split state
        split.observation = observation
        split.cur_step += 1
        split.episode_return += reward
        split.last_info = info

        done = terminated or truncated
        if done:
            split.state = RolloutState.EPISODE_DONE
            return True
        else:
            # Request next action
            self._request_action_for_split(split)
            split.state = RolloutState.WAITING_ACTION
            return False

    def _finish_episode(self, split: SplitState):
        """Handle episode completion for a split."""
        # Yield trajectory
        split.traj_id = self._replay_buffer.yield_trajectory(split.traj_id)

        # Report metrics
        self.advance_step(step_count=split.cur_step, step_type='env_step')
        self.advance_step(step_count=1, step_type='episode_num')

        self.report(
            tag='Rollout',
            key='episode_length',
            value=split.cur_step,
            step_type='env_step',
            agg_method='mean',
        )
        self.report(
            tag='Rollout',
            key='episode_return',
            value=split.episode_return,
            step_type='env_step',
            agg_method='mean',
        )

        extras = split.last_info.get('extras', {})
        for key, value in extras.items():
            self.report(
                tag='Rollout',
                key=key,
                value=value,
                step_type='env_step',
                agg_method='mean',
            )

        # Reset for next episode
        split.state = RolloutState.IDLE

    def _on_work(self):
        """
        Main work loop using double-buffered sampling.
        
        Strategy:
        1. Initialize all splits (reset environments)
        2. Round-robin through splits:
           - If split has action ready -> step environment
           - If split is done -> finish and reset
           - If split is waiting -> move to next split
        3. Continue until all splits complete at least one episode
        """
        # Initialize all splits
        for split in self._splits:
            if split.state == RolloutState.IDLE:
                self._reset_split(split)

        # Track completed episodes
        episodes_completed = 0
        target_episodes = self._num_splits  # Complete one episode per split per work cycle

        # Main double-buffered loop
        while episodes_completed < target_episodes:
            # Try each split in round-robin fashion
            made_progress = False

            for _ in range(self._num_splits):
                split = self._splits[self._current_split_idx]

                if split.state == RolloutState.WAITING_ACTION:
                    # Check if action is ready (non-blocking)
                    if self._check_action_ready(split):
                        # Step the environment
                        done = self._step_split(split)
                        made_progress = True

                        if done:
                            self._finish_episode(split)
                            episodes_completed += 1
                            # Reset split for next episode (if more episodes needed)
                            if episodes_completed < target_episodes:
                                self._reset_split(split)

                elif split.state == RolloutState.EPISODE_DONE:
                    self._finish_episode(split)
                    episodes_completed += 1
                    if episodes_completed < target_episodes:
                        self._reset_split(split)
                    made_progress = True

                elif split.state == RolloutState.IDLE:
                    self._reset_split(split)
                    made_progress = True

                # Move to next split
                self._current_split_idx = (self._current_split_idx + 1) % self._num_splits

            # If no progress was made, we need to wait
            # Use a short blocking wait on the first split that's waiting
            if not made_progress:
                for split in self._splits:
                    if split.state == RolloutState.WAITING_ACTION and split.action_requested:
                        # Blocking wait with timeout
                        event = self._replay_buffer._action_ready_events[split.traj_id]
                        event.wait(timeout=0.001)  # 1ms timeout
                        break


class RolloutWorkerPool(WorkerPool):
    """Pool of basic rollout workers."""
    worker_cls = RolloutWorker

    def __init__(
            self,
            num_workers: int,
            env_creator: Callable[[], gym.Env],
            replay_buffer: RolloutBuffer,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
    ):
        self._shutdown_event = mp.Event()
        super().__init__(
            num_workers,
            env_creator=env_creator,
            replay_buffer=replay_buffer,
            report_queue=report_queue,
            shared_metrics=shared_metrics,
            env_kwargs=env_kwargs,
        )


class DoubleBufferedRolloutWorkerPool(WorkerPool):
    """
    Pool of double-buffered rollout workers.
    
    Each worker manages multiple environment splits for improved throughput.
    Total environments = num_workers * num_splits
    """
    worker_cls = DoubleBufferedRolloutWorker

    def __init__(
            self,
            num_workers: int,
            env_creator: Callable[[], gym.Env],
            replay_buffer: RolloutBuffer,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
            num_splits: int = 2,
    ):
        """
        Args:
            num_workers: Number of worker processes
            env_creator: Factory function to create environments
            replay_buffer: Shared IPC buffer
            report_queue: Queue for metrics reporting
            shared_metrics: Shared memory metrics storage
            env_kwargs: Additional kwargs for env_creator
            num_splits: Number of environment splits per worker (default=2)
        """
        self._shutdown_event = mp.Event()
        super().__init__(
            num_workers,
            env_creator=env_creator,
            replay_buffer=replay_buffer,
            report_queue=report_queue,
            shared_metrics=shared_metrics,
            env_kwargs=env_kwargs,
            num_splits=num_splits,
        )
