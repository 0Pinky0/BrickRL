from enum import Enum
from typing import Optional, Callable, Type

import gymnasium as gym
import psutil
import torch
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from ..components.replay_buffer import SharedIPCBuffer


class AsyncState(Enum):
    DEFAULT = 0
    WAITING_RESET = 1
    WAITING_STEP = 2
    WAITING_CALL = 3


class RolloutWorker(Worker):
    _rolls = {'Collector', 'Evaluator'}

    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            replay_buffer: SharedIPCBuffer,
            shutdown_event: Type[mp.Event],
            is_evaluator: bool = False,
            report_queue: Optional[mp.Queue] = None,
            env_kwargs: Optional[dict] = None,
    ):
        super().__init__('RolloutWorker', shutdown_event, report_queue)
        # try:
        #     p = psutil.Process()
        #     num_cpus = psutil.cpu_count(logical=True)
        #     cpu_to_bind = self.worker_id % num_cpus
        #
        #     if hasattr(p, 'cpu_affinity'):
        #         p.cpu_affinity([cpu_to_bind])
        #         self.logger.info(f'[{self._worker_name}] Bound to CPU Core: {cpu_to_bind}')
        # except Exception as e:
        #     self.logger.warning(f'[{self._worker_name}] Failed to set CPU affinity: {e}')
        # try:
        #     psutil.Process().nice(12)
        # except psutil.AccessDenied:
        #     self.logger.warning('Low niceness requires sudo!')

        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self._replay_buffer = replay_buffer

        self._env: Optional[gym.Env] = None
        self._traj_id = -1
        self._max_step = self._replay_buffer.sequence_length

    def _on_start(self):
        self._env = self._env_creator()

    def _on_shutdown(self):
        self._env.close()

    def _on_work(self):
        # Request available trajectory
        self._traj_id = self._replay_buffer.request_trajectory()
        observation, info = self._env.reset()
        self._replay_buffer.write_transition(self._traj_id, observation)
        # Define Env Loop Variants
        done = False
        cur_step = 0
        episodic_return = 0.0
        # Begin Env Loop
        while not done:
            # Advance Environment Step
            action = self._replay_buffer.request_action(self._traj_id)
            observation, reward, terminated, truncated, info = self._env.step(action)
            self._replay_buffer.write_transition(self._traj_id, observation, reward, terminated, truncated)
            # Cumulate Variants
            cur_step += 1
            episodic_return += reward
            # Judge if done
            done = terminated | truncated
        self._replay_buffer.yield_trajectory(self._traj_id)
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
            value=episodic_return,
            step_type='env_step',
            agg_method='mean',
        )


class RolloutWorkerPool(WorkerPool):
    worker_cls = RolloutWorker

    def __init__(
            self,
            num_workers: int,
            env_creator: Callable[[], gym.Env],
            replay_buffer: SharedIPCBuffer,
            report_queue: Optional[mp.Queue] = None,
            env_kwargs: Optional[dict] = None,
    ):
        self._shutdown_event = mp.Event()
        super().__init__(
            num_workers,
            env_creator=env_creator,
            replay_buffer=replay_buffer,
            report_queue=report_queue,
            env_kwargs=env_kwargs,
        )
