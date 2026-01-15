from typing import Optional, Callable, Type

import gymnasium as gym
import torch.multiprocessing as mp

from .worker_base import Worker, WorkerPool
from ..components.replay_buffer import RolloutBuffer
from ..components import SharedMetrics


class EvaluatorWorker(Worker):
    def __init__(
            self,
            env_creator: Callable[[], gym.Env],
            replay_buffer: RolloutBuffer,
            shutdown_event: Type[mp.Event],
            report_queue: Optional[mp.Queue] = None,
            shared_metrics: Optional[SharedMetrics] = None,
            env_kwargs: Optional[dict] = None,
    ):
        super().__init__('EvaluateWorker', shutdown_event, report_queue, shared_metrics)
        self._env_kwargs = {}
        if isinstance(env_kwargs, dict):
            self._env_kwargs.update(env_kwargs)
        self._env_creator = env_creator
        self._replay_buffer = replay_buffer

        self._traj_id = -1
        self._env: Optional[gym.Env] = None

    def _on_start(self):
        self.allocate_resource(niceness=12, bind_cpu=True, reverse=True)
        self._env = self._env_creator()

    def _on_shutdown(self):
        self._env.close()

    def _on_work(self):
        # Request available trajectory
        observation, info = self._env.reset()
        self._traj_id = self._replay_buffer.write_transition(self._traj_id, -1, observation)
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
                -1,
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
        self._traj_id = self._replay_buffer.reset_trajectory(self._traj_id)
        self.report(
            tag='Eval',
            key='episode_length',
            value=cur_step,
            step_type='env_step',
            agg_method='mean_16',
        )
        self.report(
            tag='Eval',
            key='episode_return',
            value=episode_return,
            step_type='env_step',
            agg_method='mean_16',
        )
        extras = info.get('extras', {})
        for key, value in extras.items():
            self.report(
                tag='Eval',
                key=key,
                value=value,
                step_type='env_step',
                agg_method='mean_16',
            )


class EvaluatorWorkerPool(WorkerPool):
    worker_cls = EvaluatorWorker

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
