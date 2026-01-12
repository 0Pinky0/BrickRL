"""
Episodic Collector for High-Throughput RL Training

This module provides a multi-process episodic data collection system
with shared memory buffer, distributed inference, and parallel rollouts.

Architecture:
    Main Process
        ├── SharedReplayBuffer (TensorDict in shared memory)
        ├── SharedModelWeights (model parameters in shared memory)
        │
        ├── InferenceWorkerPool
        │   ├── InferenceWorker-0 (GPU/CPU)
        │   ├── InferenceWorker-1
        │   └── ...
        │
        ├── RolloutWorkerPool
        │   ├── RolloutWorker-0 (env interactions)
        │   ├── RolloutWorker-1
        │   └── ...
        │
        └── LearnerWorker (training on GPU)

Data Flow:
    1. RolloutWorkers step environments, write to SharedBuffer
    2. RolloutWorkers request actions from InferenceWorkers via queue
    3. InferenceWorkers batch requests, run model, return actions
    4. When episode done, RolloutWorker signals via ready_queue
    5. LearnerWorker collects ready trajectories, trains, updates SharedWeights
    6. InferenceWorkers periodically sync from SharedWeights
"""

import time
from typing import Optional, Callable, Any

import torch
import torch.multiprocessing as mp
from gymnasium import Env
from tensordict import TensorDict

from .components import SharedIPCBuffer, SharedModelWeights
from .utils import logger as brl_logger
from .workers import InferenceWorkerPool, RolloutWorkerPool, LearnerWorker, RecordWorker
from .workers.evaluate_worker import EvaluatorWorkerPool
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
        'worker_id': torch.zeros((), dtype=torch.int64),
        'reward': torch.zeros((), dtype=torch.float32),
        'terminated': torch.zeros((), dtype=torch.bool),
        'truncated': torch.zeros((), dtype=torch.bool),
        'valid': torch.zeros((), dtype=torch.bool),
    }
    agent_output = agent.forward_inference(
        TensorDict(dummy_sample).unsqueeze(0).unsqueeze(0).to(agent.device))
    dummy_sample.update(agent_output.squeeze(0).squeeze(0).to_dict(convert_tensors='numpy'))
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
            train_batch_size: int,
            num_rollout_envs: int,
            num_evaluate_envs: int = 1,
            infer_batch_size: Optional[int] = None,
            rollout_buffer_size: Optional[int] = None,
            learner_buffer_size: Optional[int] = None,
            num_actors: int = 1,
            log_dir: str = None,
            experiment_name: str = None,
    ):
        """
        Initialize the episodic collector.

        Args:
            env_creator: Factory function to create environments
        """
        self.env_creator = env_creator
        self.agent = agent

        self.sequence_length = sequence_length
        self.num_rollout_envs = num_rollout_envs
        self.num_evaluate_envs = num_evaluate_envs
        self.num_actors = num_actors

        self.infer_batch_size = infer_batch_size or num_rollout_envs
        self.train_batch_size = train_batch_size
        self.rollout_buffer_size = rollout_buffer_size or 2 * num_rollout_envs + num_evaluate_envs
        self.rollout_buffer_size = max(num_rollout_envs, self.rollout_buffer_size)
        self.learner_buffer_size = learner_buffer_size or train_batch_size
        self.learner_buffer_size = max(train_batch_size, self.learner_buffer_size)
        self.learning_rate = learning_rate
        self._logger = brl_logger
        self._log_dir = log_dir or './runs'
        time_tag = time.strftime('%Y%m%d-%H%M%S', time.localtime())
        self.experiment_name = '_'.join((
            time_tag,
            experiment_name or 'brl-experiment',
        ))

        # Set multiprocessing start method
        mp.set_start_method('spawn', force=True)

        # Components (created on start)
        self._replay_buffer: Optional[SharedIPCBuffer] = None
        self._weight_server: Optional[SharedModelWeights] = None

        self._inference_pool: Optional[InferenceWorkerPool] = None
        self._rollout_pool: Optional[RolloutWorkerPool] = None
        self._learner_worker: Optional[LearnerWorker] = None
        self._record_worker: Optional[RecordWorker] = None
        self._shutdown_event: Optional[mp.Event] = None
        self._report_queue: Optional[mp.Queue] = None

        # State
        self._started = False
        self._start_time = None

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
            workers = getattr(pool, "_workers", None)
            if not workers:
                return True
            return all(_worker_alive(w) for w in workers)

        poll_s = 0.5
        try:
            self._logger.info("[EpisodicCollector] Running (press Ctrl+C to stop)...")
            while True:
                # If any worker died unexpectedly, stop the run loop.
                if not _pool_alive(self._rollout_pool):
                    raise RuntimeError("Rollout worker exited unexpectedly")
                if not _pool_alive(self._inference_pool):
                    raise RuntimeError("Inference worker exited unexpectedly")
                if self._learner_worker is not None and not _worker_alive(self._learner_worker):
                    raise RuntimeError("Learner worker exited unexpectedly")
                if self._record_worker is not None and not _worker_alive(self._record_worker):
                    raise RuntimeError("Stats worker exited unexpectedly")

                time.sleep(poll_s)

        except KeyboardInterrupt:
            self._logger.info("[EpisodicCollector] KeyboardInterrupt received, shutting down...")
        finally:
            self.shutdown()

    def start(self):
        """Start all worker processes."""
        if self._started:
            return

        self._logger.info('[EpisodicCollector] Starting...')

        # Create shutdown event
        self._shutdown_event = mp.Event()
        self._report_queue = mp.Queue(maxsize=10000)

        self._weight_server = SharedModelWeights(self.agent.model)
        sample_recipe = dummy_run(self.env_creator, self.agent)
        self._replay_buffer = SharedIPCBuffer(
            sample_recipe,
            self.rollout_buffer_size,
            self.sequence_length,
        )
        # Rollout Worker
        self._learner_worker = LearnerWorker(
            self.agent,
            self._weight_server,
            self._replay_buffer,
            self.train_batch_size,
            self._shutdown_event,
            learning_rate=self.learning_rate,
            report_queue=self._report_queue,
        )
        self._inference_pool = InferenceWorkerPool(
            self.num_actors,
            self.agent,
            self._weight_server,
            self._replay_buffer,
            self.infer_batch_size,
            report_queue=self._report_queue,
        )
        self._rollout_pool = RolloutWorkerPool(
            self.num_rollout_envs,
            self.env_creator,
            self._replay_buffer,
            report_queue=self._report_queue,
        )
        self._evaluate_pool = EvaluatorWorkerPool(
            self.num_evaluate_envs,
            self.env_creator,
            self._replay_buffer,
            report_queue=self._report_queue,
        )
        self._record_worker = RecordWorker(
            report_queue=self._report_queue,
            shutdown_event=self._shutdown_event,
            log_dir=f'{self._log_dir}/{self.experiment_name}',
        )

        self._rollout_pool.start()
        self._evaluate_pool.start()
        self._learner_worker.start()
        self._inference_pool.start()
        self._record_worker.start()

        # Wait for subprocess initialization to complete
        ready_timeout_s = 60.0
        if self._rollout_pool is not None and not self._rollout_pool.wait_ready(timeout=ready_timeout_s):
            raise RuntimeError("Rollout workers failed to initialize in time")
        if self._inference_pool is not None and not self._inference_pool.wait_ready(timeout=ready_timeout_s):
            raise RuntimeError("Inference workers failed to initialize in time")
        if self._learner_worker is not None and not self._learner_worker.wait_ready(timeout=ready_timeout_s):
            raise RuntimeError("Learner worker failed to initialize in time")
        if self._record_worker is not None and not self._record_worker.wait_ready(timeout=ready_timeout_s):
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

        if self._inference_pool is not None:
            self._inference_pool.shutdown(timeout=timeout / 3)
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

        del self._replay_buffer
        del self._weight_server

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
