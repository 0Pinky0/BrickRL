"""
Rollout Workers for Environment Sampling

This module provides rollout workers that interact with environments
and collect experience data for training.

Supports both single-buffered and double-buffered sampling strategies.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable, Type
import time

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


@dataclass
class EnvSlot:
    env: gym.Env
    env_id: int
    state: EnvState = EnvState.WAITING_RESET
    traj_id: int = -1
    episode_step: int = 0
    episode_return: float = 0.0
    episode_info: dict[str, int | float] = field(default_factory=dict)
    episode_profile: dict[str, float] = field(default_factory=dict)
    episode_profile_count: int = 0
    pending_action: bool = False
    wait_start_time: Optional[float] = None


class RolloutWorker(Worker):
    """
    Rollout worker that can run multiple environment slots per process.
    When slot_count > 1, action requests overlap with other env steps.
    """

    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            rollout_buffer: RolloutBuffer,
            shutdown_event: Type[mp.Event],
            worker_id: int,
            is_evaluator: bool = False,
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
            slot_count: int = 1,
    ):
        super().__init__('RolloutWorker', shutdown_event, report_queue, shared_metrics)
        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self.rollout_buffer = rollout_buffer
        self.is_evaluator = is_evaluator
        self.tag = 'Eval' if is_evaluator else 'Rollout'

        self._slot_count = max(1, int(slot_count))
        self._async_actions = self._slot_count > 1
        self._slots: list[EnvSlot] = []
        self._next_slot_idx = 0
        self._idle_sleep_s = 0.0005


    def _on_start(self):
        self.allocate_resource(niceness=12, bind_cpu=True, reverse=False)
        self._slots = []
        for i in range(self._slot_count):
            env_id = i + self.worker_id * self._slot_count
            env = self._env_creator(
                # worker_id=env_id, is_eval=self.is_evaluator
            )
            slot = EnvSlot(env=env, env_id=env_id, episode_profile=self._new_episode_profile())
            self._slots.append(slot)
        self._next_slot_idx = 0

    def _on_shutdown(self):
        for slot in self._slots:
            slot.env.close()

    @staticmethod
    def _new_episode_profile() -> dict[str, float]:
        return {
            'time_env_total': 0.0,
            'time_env_reset': 0.0,
            'time_env_wait': 0.0,
            'time_env_step': 0.0,
            'ratio_env_wait': 0.0,
        }

    def _submit_action_request(self, slot: EnvSlot):
        self.rollout_buffer.submit_action_request(slot.traj_id)
        slot.pending_action = True
        slot.wait_start_time = time.perf_counter()

    @staticmethod
    def _consume_wait_time(slot: EnvSlot) -> float:
        if slot.wait_start_time is None:
            return 0.0
        wait_elapsed = time.perf_counter() - slot.wait_start_time
        slot.wait_start_time = None
        return max(0.0, wait_elapsed)

    def _report_episode(self, slot: EnvSlot):
        self.report(
            tag=self.tag,
            key='episode_length',
            value=slot.episode_step,
            agg_method='mean',
        )
        self.report(
            tag=self.tag,
            key='episode_return',
            value=slot.episode_return,
            agg_method='mean',
        )
        for key, value in slot.episode_info.items():
            self.report(
                tag=self.tag,
                key=key,
                value=value,
                agg_method='mean',
            )
        for key, value in slot.episode_profile.items():
            self.report(
                tag='System',
                key=key,
                value=value / max(1, slot.episode_profile_count),
                agg_method='mean',
            )
            slot.episode_profile[key] = 0.0
        slot.episode_profile_count = 0

    def _on_work(self):
        progressed = False
        for _ in range(len(self._slots)):
            slot = self._slots[self._next_slot_idx]
            worker_id = -1 if self.is_evaluator else slot.env_id
            self._next_slot_idx = (self._next_slot_idx + 1) % len(self._slots)
            if self._advance_slot(slot, worker_id):
                progressed = True
        if not progressed:
            time.sleep(self._idle_sleep_s)

    def _advance_slot(self, slot: EnvSlot, worker_id: int) -> bool:
        match slot.state:
            case EnvState.WAITING_RESET:
                with Timer() as t_reset:
                    observation, info = slot.env.reset()
                    slot.traj_id = self.rollout_buffer.write_transition(slot.traj_id, worker_id, observation)
                slot.episode_step = 0
                slot.episode_return = 0.0
                slot.episode_info = {}
                slot.episode_profile = self._new_episode_profile()
                slot.episode_profile['time_env_reset'] = t_reset.elapsed
                slot.episode_profile_count = 0
                slot.pending_action = False
                slot.wait_start_time = None
                slot.state = EnvState.ENV_LOOP
                if self._async_actions:
                    self._submit_action_request(slot)
                return True
            case EnvState.ENV_LOOP:
                if self._async_actions:
                    if slot.pending_action:
                        if not self.rollout_buffer.is_action_ready(slot.traj_id):
                            return False
                        wait_elapsed = self._consume_wait_time(slot)
                        action = self.rollout_buffer.consume_action(slot.traj_id)
                        slot.pending_action = False
                    else:
                        self._submit_action_request(slot)
                        return True
                else:
                    with Timer() as t_wait:
                        action = self.rollout_buffer.request_action(slot.traj_id)
                    wait_elapsed = t_wait.elapsed
                with Timer() as t_step:
                    observation, reward, terminated, truncated, info = slot.env.step(action)
                    slot.traj_id = self.rollout_buffer.write_transition(
                        slot.traj_id,
                        worker_id,
                        observation,
                        reward,
                        terminated,
                        truncated,
                    )
                slot.episode_step += 1
                slot.episode_return += reward
                t_total = wait_elapsed + t_step.elapsed
                slot.episode_profile['time_env_total'] += t_total
                slot.episode_profile['time_env_wait'] += wait_elapsed
                slot.episode_profile['time_env_step'] += t_step.elapsed
                if t_total > 0:
                    slot.episode_profile['ratio_env_wait'] += wait_elapsed / t_total
                slot.episode_profile_count += 1
                if terminated or truncated:
                    slot.episode_info = info.get('extras', {})
                    slot.state = EnvState.EPISODE_DONE
                    slot.episode_profile['time_env_reset'] *= slot.episode_profile_count
                elif self._async_actions:
                    self._submit_action_request(slot)
                return True
            case EnvState.EPISODE_DONE:
                if self.is_evaluator:
                    slot.traj_id = self.rollout_buffer.reset_trajectory(slot.traj_id)
                else:
                    self.rollout_buffer.yield_trajectory(slot.traj_id)
                    slot.traj_id = -1
                    self.advance_step(step_count=slot.episode_step)
                    self.advance_step(
                        step_count=1,
                        step_type='episode_num',
                    )
                self._report_episode(slot)
                slot.state = EnvState.WAITING_RESET
                return True
        return False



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
            slot_count: int = 1,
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
            slot_count=slot_count,
        )

    def init_workers(self, **worker_kwargs):
        # Create rollout workers
        for i in range(self.num_rollout_workers):
            worker = self.worker_cls(
                worker_id=i,
                shutdown_event=self._shutdown_event,
                shared_metrics=self.shared_metrics,
                is_evaluator=False,
                **worker_kwargs,
            )
            self._workers.append(worker)
        # Create evaluate workers
        for i in range(self.num_evaluate_workers):
            worker = self.worker_cls(
                worker_id=self.num_rollout_workers + i,
                shutdown_event=self._shutdown_event,
                shared_metrics=self.shared_metrics,
                is_evaluator=True,
                **worker_kwargs,
            )
            self._workers.append(worker)
