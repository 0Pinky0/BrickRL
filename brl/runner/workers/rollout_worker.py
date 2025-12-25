from typing import Optional, Callable, Type

import gymnasium as gym
import psutil
import torch
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from ..components.replay_buffer import EpisodicReplayBuffer


class RolloutWorker(Worker):
    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            replay_buffer: EpisodicReplayBuffer,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            env_kwargs: Optional[dict] = None,
    ):
        super().__init__('RolloutWorker', shutdown_event, report_queue)
        torch.set_num_threads(1)

        # === 新增：CPU 核心绑定逻辑 ===
        try:
            # 获取当前进程对象
            p = psutil.Process()
            
            # 获取系统逻辑核心数
            num_cpus = psutil.cpu_count(logical=True)
            
            # 简单的绑定策略：根据 worker_id 取模
            # 注意：通常建议预留 Core 0 给操作系统或主进程，所以这里 +1 或做偏移
            # 假设 worker_id 从 1 开始
            cpu_to_bind = self.worker_id % num_cpus
            
            # 设置亲和性 (Linux/Windows 均支持)
            if hasattr(p, "cpu_affinity"):
                p.cpu_affinity([cpu_to_bind])
                self.logger.info(f'[{self._worker_name}] Bound to CPU Core: {cpu_to_bind}')
        except Exception as e:
            self.logger.warning(f'[{self._worker_name}] Failed to set CPU affinity: {e}')
        # ============================

        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self._replay_buffer = replay_buffer

        self._env: Optional[gym.Env] = None
        self._traj_id = 0
        self._max_step = self._replay_buffer.max_episode_steps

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
            truncated |= cur_step >= self._max_step
            # Judge if done
            done = terminated | truncated
        self._replay_buffer.yield_trajectory(self._traj_id)
        # self._logger.info(f'[{self._worker_name}] Episodic Return: {episodic_return}')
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
            key='episodic_return',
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
            replay_buffer: EpisodicReplayBuffer,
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
