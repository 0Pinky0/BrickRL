"""
Episodic Collector for High-Throughput RL Training

This module provides a multi-process episodic data collection system
with shared memory buffer, distributed inference, and parallel rollouts.
"""
import math
import time
from typing import Optional, Callable, Any

import torch
import torch.multiprocessing as mp
from gymnasium import Env
from tensordict import TensorDict

from .components import RolloutBuffer, SharedModelWeights, SharedMetrics
from .utils import logger as brl_logger
from .workers import InferenceWorkerPool, RolloutWorkerPool, LearnerWorker, RecordWorker
from .workers.adaptive_batch_controller import AdaptiveBatchConfig
from ..agent.agent_base import BRLAgent


def dummy_run(
        env_creator: Callable[[], Env],
        agent: BRLAgent,
):
    dummy_env = env_creator()
    dummy_obs = dummy_env.observation_space.sample()
    dummy_action = dummy_env.action_space.sample()
    dummy_env.close()
    del dummy_env
    dummy_sample = {
        'observation': dummy_obs,
        'action': dummy_action,
        'reward': torch.zeros((), dtype=torch.float32),
        'terminated': torch.zeros((), dtype=torch.bool),
        'truncated': torch.zeros((), dtype=torch.bool),
        'valid': torch.zeros((), dtype=torch.bool),
        'worker_id': torch.zeros((), dtype=torch.int64),
    }
    dummy_extras = agent.init_extras()
    dummy_sample.update(dummy_extras)
    agent_output = agent.forward_inference(
        TensorDict(dummy_sample).unsqueeze(0).to(agent.device))
    if 'next' in agent_output:
        agent_output.pop('next')
    dummy_sample.update(agent_output.squeeze(0).to_dict(convert_tensors='numpy'))
    return dummy_sample


class BrlRunner:
    """
    Main orchestrator for episodic data collection and training.

    This class manages the lifecycle of all worker processes and
    provides a simple interface for RL training.
    """

    def __init__(
            self,
            env_creator: Callable[[], Env],
            agent: BRLAgent,
            sequence_length: int,
            learning_rate: float,
            learning_batch_size: int,
            num_rollout_envs: int,
            num_evaluate_envs: int = 1,
            infer_batch_size: Optional[int] = None,
            rollout_buffer_scale: int | float = 2,
            min_replay_size: Optional[int] = None,
            max_replay_size: Optional[int] = None,
            replay_period: Optional[int] = None,
            replay_epochs: Optional[int] = None,
            replay_memmap: bool = False,
            replay_memmap_path: str = None,
            sequence_overlap: int = 0,
            num_actors: int = 1,
            log_dir: str = None,
            experiment_name: str = None,
            max_step_to_stop: Optional[int] = None,
            max_return_to_stop: Optional[float] = None,
            stop_window: int = 10,
            checkpoint_save_interval: int = 0,
            sync_weights_interval: float = 0.0,
            init_timeout: Optional[float] = None,
            report_queue_maxsize: int = 10000,
            poll_interval_s: float = 1.5,
            rollout_slots_per_worker: int = 1,
            # Adaptive inference parameters
            adaptive_inference: bool = False,
            adaptive_config: Optional[AdaptiveBatchConfig] = None,
            # Multi-policy selfplay parameters
            policy_names: Optional[list[str]] = None,
            policy_num_actors: Optional[dict[str, int]] = None,
            policy_assigner: Optional[Callable[[Any, dict], dict[str, Optional[list[int]]]]] = None,
    ):
        """
        Initialize the episodic collector.

        Args:
            env_creator: Factory function to create environments.
            agent: Agent to be trained.
            sequence_length: Sequence length of each sample.
            sequence_overlap: How many steps to overlap between adjacent trajectories
            learning_rate: Optimizer learning rate.
            learning_batch_size: Batch size of a single learn step.
            num_actors: Number of inference worker to deploy.
            num_rollout_envs: Number of rollout workers (each has N env slots).
            num_evaluate_envs: Number of environments for evaluate.
            infer_batch_size: Max batch size to start an inference.
            rollout_buffer_scale: How many times the buffer size is relative to env numbers.
            min_replay_size: Minimum sample number to begin learning.
            max_replay_size: Maximum sample number of the replay buffer.
            replay_period: How many sample to receive between adjacent learner step.
            replay_epochs: How many epoches to be trained in a learner step.
            replay_memmap: Whether use memmap tensor as replay buffer storage (Recommended for large buffers).
            replay_memmap_path: Path to store memmap files.
            log_dir: Path to store logs and checkpoints.
            experiment_name: Name of the experiment.
            max_step_to_stop: Stop training when train_step reaches this value.
            max_return_to_stop: Stop training when average episode return reaches this value.
            stop_window: Number of consecutive checks required to trigger stop.
            checkpoint_save_interval: Environment steps interval to save checkpoint. 0 means every 100 train steps.
            rollout_slots_per_worker: Number of env slots per rollout worker.
            report_queue_maxsize: Max size for report queue before dropping stats.
            poll_interval_s: Poll interval for worker health checks.
            policy_names: List of policy names for multi-policy inference (default includes "default").
            policy_num_actors: Per-policy inference worker counts.
            policy_assigner: Callable that assigns player indices to policies per episode.
        """
        self.env_creator = env_creator
        self.agent = agent

        self.sequence_length = sequence_length
        self.sequence_overlap = sequence_overlap
        self.num_rollout_envs = num_rollout_envs
        self.num_evaluate_envs = num_evaluate_envs

        self.policy_names = policy_names or ['default']
        if 'default' not in self.policy_names:
            self.policy_names.insert(0, 'default')
        self.policy_num_actors = policy_num_actors or {}
        self.num_actors = self.policy_num_actors.get('default', num_actors)
        self.rollout_slots_per_worker = max(1, int(rollout_slots_per_worker))
        self.policy_assigner = policy_assigner

        total_rollout_slots = self.num_rollout_envs * self.rollout_slots_per_worker
        self.infer_batch_size = infer_batch_size or total_rollout_slots
        self.train_batch_size = learning_batch_size
        rollout_buffer_scale = max(2.0, rollout_buffer_scale)
        self.rollout_buffer_size = math.ceil(rollout_buffer_scale * total_rollout_slots) + num_evaluate_envs

        self.min_replay_size = min_replay_size or learning_batch_size
        self.max_replay_size = max_replay_size or learning_batch_size
        self.max_replay_size = max(learning_batch_size, self.max_replay_size)
        self.replay_period = replay_period or learning_batch_size
        self.replay_epochs = replay_epochs or 1
        self.replay_memmap = replay_memmap or (self.max_replay_size >= 5 * self.train_batch_size)
        self.replay_memmap_path = replay_memmap_path

        self.learning_rate = learning_rate
        self._logger = brl_logger
        self._log_dir = log_dir or './runs'
        time_tag = time.strftime('%Y%m%d-%H%M%S', time.localtime())
        self.experiment_name = '_'.join((
            time_tag,
            experiment_name or 'brl-experiment',
        ))

        self.max_step_to_stop = max_step_to_stop
        self.max_return_to_stop = max_return_to_stop
        self.stop_window = stop_window
        self.checkpoint_save_interval = checkpoint_save_interval
        self.sync_weights_interval = sync_weights_interval
        self._stop_conditions_met_count = 0
        self.init_timeout = init_timeout
        self._report_queue_maxsize = max(1, int(report_queue_maxsize))
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self.adaptive_inference = adaptive_inference
        self.adaptive_config = adaptive_config

        # Set multiprocessing start method
        mp.set_start_method('spawn', force=True)

        # Components (created on start)
        self.rollout_buffer: Optional[RolloutBuffer] = None
        self._weight_server: Optional[SharedModelWeights] = None
        self._shared_metrics: Optional[SharedMetrics] = None
        self._policy_weight_servers: dict[str, SharedModelWeights] = {}

        self._inference_pool: Optional[InferenceWorkerPool] = None
        self._inference_pools: dict[str, InferenceWorkerPool] = {}
        self._rollout_pool: Optional[RolloutWorkerPool] = None
        self._learner_worker: Optional[LearnerWorker] = None
        self._record_worker: Optional[RecordWorker] = None
        self._shutdown_event: Optional[mp.Event] = None
        self._report_queue: Optional[mp.Queue] = None

        # State
        self._started = False
        self._start_time = None

    def _query_metric(self, key: str, timeout: float = 1.0) -> Optional[float | int]:
        """Query a metric from SharedMetrics (main process version)."""
        if self._shared_metrics is None:
            return None
        return self._shared_metrics.get(key)

    def _check_stop_conditions(self) -> bool:
        """Check if training stop conditions are met."""
        if self.max_step_to_stop is None and self.max_return_to_stop is None:
            return False

        current_step = self._query_metric('env_step')
        current_return = self._query_metric(
            'Eval/episode_return' if self.num_evaluate_envs > 0 else 'Rollout/episode_return')

        conditions = []

        if self.max_step_to_stop is not None and current_step is not None:
            conditions.append(current_step >= self.max_step_to_stop)

        if self.max_return_to_stop is not None and current_return is not None:
            conditions.append(current_return >= self.max_return_to_stop)

        if len(conditions) > 0 and any(conditions):
            self._stop_conditions_met_count += 1
            if self._stop_conditions_met_count >= self.stop_window:
                self._logger.info(
                    f"Stop conditions met: step={current_step}, return={current_return}"
                )
                return True
        else:
            self._stop_conditions_met_count = 0

        return False

    def run(self):
        """
        Start the runner and block the main process until interrupted.

        This is a convenience API for scripts. It will:
        - call :meth:`start`
        - keep the main process alive in a lightweight loop
        - call :meth:`shutdown` on exit (KeyboardInterrupt / error / worker crash)
        """
        self.start()

        def _worker_alive(worker: Any) -> bool:
            proc = getattr(worker, "_process", None)
            if proc is None:
                return True
            return proc.is_alive()

        def _pool_alive(pool: Any) -> bool:
            if pool is None:
                return True
            workers = getattr(pool, '_workers', None)
            if not workers:
                return True
            return all(_worker_alive(w) for w in workers)

        def _pools_alive(pools: dict[str, Any]) -> bool:
            if not pools:
                return True
            return all(_pool_alive(pool) for pool in pools.values())

        poll_s = self._poll_interval_s
        try:
            self._logger.info('[EpisodicCollector] Running (press Ctrl+C to stop)...')
            while True:
                # If any worker died unexpectedly, stop the run loop.
                if not _pool_alive(self._rollout_pool):
                    raise RuntimeError('Rollout worker exited unexpectedly')
                if not _pools_alive(self._inference_pools):
                    raise RuntimeError('Inference worker exited unexpectedly')
                if self._learner_worker is not None and not _worker_alive(self._learner_worker):
                    raise RuntimeError('Learner worker exited unexpectedly')
                if self._record_worker is not None and not _worker_alive(self._record_worker):
                    raise RuntimeError('Record worker exited unexpectedly')

                if self._check_stop_conditions():
                    self._logger.info('[EpisodicCollector] Stop conditions met, shutting down...')
                    break

                time.sleep(poll_s)

        except KeyboardInterrupt:
            self._logger.info('[EpisodicCollector] KeyboardInterrupt received, shutting down...')
        finally:
            self.shutdown()

    def start(self):
        """Start all worker processes."""
        if self._started:
            return

        self._logger.info('[EpisodicCollector] Starting...')

        # Create shutdown event
        self._shutdown_event = mp.Event()
        self._report_queue = mp.Queue(maxsize=self._report_queue_maxsize)

        self._weight_server = SharedModelWeights(self.agent.model)
        self._shared_metrics = SharedMetrics()
        sample_recipe = dummy_run(self.env_creator, self.agent)
        self.rollout_buffer = RolloutBuffer(
            sample_recipe,
            self.rollout_buffer_size,
            self.sequence_length,
            self.sequence_overlap,
            policy_names=self.policy_names,
        )
        self._policy_weight_servers = {'default': self._weight_server}
        for policy_name in self.policy_names:
            if policy_name == 'default':
                continue
            self._policy_weight_servers[policy_name] = SharedModelWeights(self.agent.model)
        # Rollout Worker
        self._learner_worker = LearnerWorker(
            agent=self.agent,
            weight_server=self._weight_server,
            rollout_buffer=self.rollout_buffer,
            train_batch_size=self.train_batch_size,
            min_replay_size=self.min_replay_size,
            max_replay_size=self.max_replay_size,
            replay_period=self.replay_period,
            replay_epochs=self.replay_epochs,
            learning_rate=self.learning_rate,
            report_queue=self._report_queue,
            memmap=self.replay_memmap,
            memmap_path=self.replay_memmap_path,
            shutdown_event=self._shutdown_event,
            log_dir=f'{self._log_dir}/{self.experiment_name}',
            checkpoint_save_interval=self.checkpoint_save_interval,
            shared_metrics=self._shared_metrics,
        )
        self._inference_pools = {}
        for policy_name in self.policy_names:
            num_workers = self.policy_num_actors.get(
                policy_name,
                self.num_actors if policy_name == 'default' else 1,
            )
            sync_interval = self.sync_weights_interval if policy_name == 'default' else float('inf')
            pool = InferenceWorkerPool(
                num_workers,
                self.agent,
                self._policy_weight_servers[policy_name],
                self.rollout_buffer,
                self.infer_batch_size,
                report_queue=self._report_queue,
                shared_metrics=self._shared_metrics,
                policy_name=policy_name,
                sync_weights_interval=sync_interval,
                adaptive_mode=self.adaptive_inference,
                adaptive_config=self.adaptive_config,
            )
            self._inference_pools[policy_name] = pool
        self._inference_pool = self._inference_pools.get('default')
        self._rollout_pool = RolloutWorkerPool(
            num_rollout_workers=self.num_rollout_envs,
            num_evaluate_workers=self.num_evaluate_envs,
            env_creator=self.env_creator,
            rollout_buffer=self.rollout_buffer,
            report_queue=self._report_queue,
            shared_metrics=self._shared_metrics,
            slot_count=self.rollout_slots_per_worker,
            policy_names=self.policy_names,
            policy_assigner=self.policy_assigner,
            default_policy_name='default',
        )
        self._record_worker = RecordWorker(
            report_queue=self._report_queue,
            shutdown_event=self._shutdown_event,
            log_dir=f'{self._log_dir}/{self.experiment_name}',
            shared_metrics=self._shared_metrics,
        )

        self._rollout_pool.start()
        self._learner_worker.start()
        for pool in self._inference_pools.values():
            pool.start()
        self._record_worker.start()

        # Wait for subprocess initialization to complete
        if self._rollout_pool is not None and not self._rollout_pool.wait_ready(timeout=self.init_timeout):
            raise RuntimeError("Rollout workers failed to initialize in time")
        for policy_name, pool in self._inference_pools.items():
            if pool is not None and not pool.wait_ready(timeout=self.init_timeout):
                raise RuntimeError(f"Inference workers failed to initialize in time for policy {policy_name}")
        if self._learner_worker is not None and not self._learner_worker.wait_ready(timeout=self.init_timeout):
            raise RuntimeError("Learner worker failed to initialize in time")
        if self._record_worker is not None and not self._record_worker.wait_ready(timeout=self.init_timeout):
            raise RuntimeError("Stats worker failed to initialize in time")

        self._started = True
        self._start_time = time.time()
        self._logger.info('[EpisodicCollector] All components ready!')

    def shutdown(self, timeout: float = 10.0):
        """Shutdown all worker processes."""
        if not self._started:
            return

        self._logger.info('[EpisodicCollector] Shutting down...')

        # Signal shutdown
        if self._shutdown_event is not None:
            self._shutdown_event.set()

        # Shutdown in order: rollout -> inference -> learner
        if self._rollout_pool is not None:
            self._rollout_pool.shutdown(timeout=timeout / 3)
            self._logger.info('[EpisodicCollector] Rollout workers stopped')

        if self._inference_pools:
            for pool in self._inference_pools.values():
                pool.shutdown(timeout=timeout / 3)
            self._logger.info('[EpisodicCollector] Inference workers stopped')

        if self._learner_worker is not None:
            self._learner_worker.join(timeout=timeout / 3)
            self._learner_worker.terminate()
            self._logger.info('[EpisodicCollector] Learner worker stopped')

        if self._record_worker is not None:
            self._record_worker.join(timeout=timeout / 3)
            self._record_worker.terminate()
            self._logger.info('[EpisodicCollector] Stats worker stopped')

        self._started = False

        if self._report_queue is not None:
            try:
                self._report_queue.close()
                self._report_queue.join_thread()
            except Exception:
                pass
        if self.rollout_buffer is not None:
            try:
                self.rollout_buffer.close()
            except Exception:
                pass
        if self._shared_metrics is not None:
            try:
                self._shared_metrics.close()
            except Exception:
                pass

        self._policy_weight_servers.clear()

        del self.rollout_buffer
        del self._weight_server
        del self._shared_metrics
        del self._policy_weight_servers

        import gc
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.ipc_collect()

        elapsed = time.time() - self._start_time if self._start_time else 0.0
        self._logger.info(f'[EpisodicCollector] Shutdown complete (ran for {elapsed:.1f}s)')

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
        return False
