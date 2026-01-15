"""
Rollout Workers for Environment Sampling

This module provides rollout workers that interact with environments
and collect experience data for training.

Supports both single-buffered and double-buffered sampling strategies.
"""

from enum import Enum
from typing import Optional, Callable, Type, Any
import math

import gymnasium as gym
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from ..components import SharedMetrics
from ..components.replay_buffer import RolloutBuffer
from ..utils.timer import Timer


class EnvState(Enum):
    """State of a rollout split."""
    WAITING_RESET = 0
    ENV_LOOP = 1
    EPISODE_DONE = 2


class RolloutWorker(Worker):
    """
    Basic rollout worker that runs a single environment.
    Uses blocking action requests - simple but may have higher latency.
    """

    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            rollout_buffer: RolloutBuffer,
            shutdown_event: Type[mp.Event],
            is_evaluator: bool = False,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
    ):
        super().__init__('RolloutWorker', shutdown_event, report_queue, shared_metrics)
        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self.rollout_buffer = rollout_buffer
        self.is_evaluator = is_evaluator
        self.tag = 'Eval' if is_evaluator else 'Rollout'

        self._traj_id = -1
        self._env: Optional[gym.Env] = None

        self._state: Optional[EnvState] = None
        self.episode_step: Optional[int] = None
        self.episode_return: Optional[float] = None
        self.episode_info: Optional[dict[str, int | float]] = None
        self.episode_profile: Optional[dict[str, float]] = None
        self.episode_profile_count: Optional[int] = None

    def _on_start(self):
        self.allocate_resource(niceness=12, bind_cpu=True, reverse=False)
        self._env = self._env_creator()
        self.episode_profile = {
            'time_env_total': 0.0,
            'time_env_reset': 0.0,
            'time_env_wait': 0.0,
            'time_env_step': 0.0,
            'ratio_env_wait': 0.0,
        }
        self.episode_profile_count = 0
        self._state = EnvState.WAITING_RESET

    def _on_shutdown(self):
        self._env.close()

    def _on_work(self):
        worker_id = -1 if self.is_evaluator else self.worker_id
        match self._state:
            case EnvState.WAITING_RESET:
                with Timer() as t_reset:
                    # Request available trajectory
                    observation, info = self._env.reset()
                    self._traj_id = self.rollout_buffer.write_transition(self._traj_id, worker_id, observation)
                # Define Env Loop Variants
                self.episode_step = 0
                self.episode_return = 0.0
                self._state = EnvState.ENV_LOOP
                self.episode_profile['time_env_reset'] = t_reset.elapsed
            case EnvState.ENV_LOOP:
                with Timer() as t_wait:
                    action = self.rollout_buffer.request_action(self._traj_id)
                with Timer() as t_step:
                    observation, reward, terminated, truncated, info = self._env.step(action)
                    self._traj_id = self.rollout_buffer.write_transition(
                        self._traj_id,
                        worker_id,
                        observation,
                        reward,
                        terminated,
                        truncated,
                    )
                    # Cumulate Variants
                    self.episode_step += 1
                    self.episode_return += reward
                # Record profiles
                t_total = t_wait.elapsed + t_step.elapsed
                self.episode_profile['time_env_total'] += t_total
                self.episode_profile['time_env_wait'] += t_wait.elapsed
                self.episode_profile['time_env_step'] += t_step.elapsed
                self.episode_profile['ratio_env_wait'] += t_wait.elapsed / t_total
                self.episode_profile_count += 1
                # Judge if done
                if terminated or truncated:
                    self.episode_info = info.get('extras', {})
                    self._state = EnvState.EPISODE_DONE
                    self.episode_profile['time_env_reset'] *= self.episode_profile_count
            case EnvState.EPISODE_DONE:
                if self.is_evaluator:
                    self._traj_id = self.rollout_buffer.reset_trajectory(self._traj_id)
                else:
                    self.rollout_buffer.yield_trajectory(self._traj_id)
                    self._traj_id = -1
                    self.advance_step(step_count=self.episode_step)
                    self.advance_step(
                        step_count=1,
                        step_type='episode_num',
                    )
                self.report(
                    tag=self.tag,
                    key='episode_length',
                    value=self.episode_step,
                    agg_method='mean',
                )
                self.report(
                    tag=self.tag,
                    key='episode_return',
                    value=self.episode_return,
                    agg_method='mean',
                )
                for key, value in self.episode_info.items():
                    self.report(
                        tag=self.tag,
                        key=key,
                        value=value,
                        agg_method='mean',
                    )
                for key, value in self.episode_profile.items():
                    self.report(
                        tag='System',
                        key=key,
                        value=value / max(1, self.episode_profile_count),
                        agg_method='mean',
                    )
                    self.episode_profile[key] = 0.0
                self.episode_profile_count = 0
                self._state = EnvState.WAITING_RESET


class RolloutWorkerPool(WorkerPool):
    """Pool of basic rollout workers."""
    worker_cls = RolloutWorker

    def __init__(
            self,
            num_rollout_workers: int,
            num_evaluate_workers: int,
            env_creator: Callable[[], gym.Env],
            rollout_buffer: RolloutBuffer,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
    ):
        self._shutdown_event = mp.Event()
        self.num_rollout_workers = num_rollout_workers
        self.num_evaluate_workers = num_evaluate_workers
        super().__init__(
            num_rollout_workers + num_evaluate_workers,
            env_creator=env_creator,
            rollout_buffer=rollout_buffer,
            report_queue=report_queue,
            shared_metrics=shared_metrics,
            env_kwargs=env_kwargs,
        )

    def init_workers(self, **worker_kwargs):
        # Create rollout workers
        for i in range(self.num_rollout_workers):
            worker = self.worker_cls(
                shutdown_event=self._shutdown_event,
                shared_metrics=self.shared_metrics,
                is_evaluator=False,
                **worker_kwargs,
            )
            self._workers.append(worker)
        # Create evaluate workers
        for i in range(self.num_evaluate_workers):
            worker = self.worker_cls(
                shutdown_event=self._shutdown_event,
                shared_metrics=self.shared_metrics,
                is_evaluator=True,
                **worker_kwargs,
            )
            self._workers.append(worker)
