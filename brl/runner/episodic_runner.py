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

from .components import EpisodicReplayBuffer, SharedModelWeights
from .workers import InferenceWorkerPool, RolloutWorkerPool, LearnerWorker, RecordWorker
from ..agent.agent_base import AgentBase
from ..learner.objective_base import LossModule
from ..utils import logger as brl_logger


class EpisodicRunner:
    """
    Main orchestrator for episodic data collection and training.

    This class manages the lifecycle of all worker processes and
    provides a simple interface for RL training.
    """

    def __init__(
            self,
            env_creator: Callable[[], Env],
            agent: AgentBase,
            loss_module: LossModule,
            max_episode_steps: int,
            num_envs: int,
            num_actors: int,
            infer_batch_size: int,
            train_batch_size: int,
            buffer_size: Optional[int] = None,
            log_dir: str = None,
    ):
        """
        Initialize the episodic collector.

        Args:
            env_creator: Factory function to create environments
        """
        self.env_creator = env_creator
        self.agent = agent
        self.loss_module = loss_module

        self.max_episode_steps = max_episode_steps
        self.num_envs = num_envs
        self.num_actors = num_actors
        self.infer_batch_size = infer_batch_size
        self.train_batch_size = train_batch_size
        self.buffer_size = buffer_size or 2 * self.num_envs
        self._logger = brl_logger
        self._log_dir = log_dir or '.'

        # Set multiprocessing start method
        mp.set_start_method('spawn', force=True)

        # Components (created on start)
        self._replay_buffer: Optional[EpisodicReplayBuffer] = None
        self._weight_server: Optional[SharedModelWeights] = None

        self._inference_pool: Optional[InferenceWorkerPool] = None
        self._rollout_pool: Optional[RolloutWorkerPool] = None
        self._learner: Optional[LearnerWorker] = None
        self._stats_worker: Optional[RecordWorker] = None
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
                if self._learner is not None and not _worker_alive(self._learner):
                    raise RuntimeError("Learner worker exited unexpectedly")
                if self._stats_worker is not None and not _worker_alive(self._stats_worker):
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
        self._replay_buffer = EpisodicReplayBuffer(
            self.env_creator,
            self.buffer_size,
            self.max_episode_steps,
            device=torch.device('cpu'),
        )
        # Rollout Worker
        self._rollout_pool = RolloutWorkerPool(
            self.num_envs,
            self.env_creator,
            self._replay_buffer,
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
        self._learner = LearnerWorker(
            self.agent,
            self._weight_server,
            self._replay_buffer,
            self.loss_module,
            self.train_batch_size,
            self._shutdown_event,
            report_queue=self._report_queue,
        )
        self._stats_worker = RecordWorker(
            report_queue=self._report_queue,
            shutdown_event=self._shutdown_event,
            log_dir=f'./runs/brickrl_exp_{int(time.time())}',
        )

        self._rollout_pool.start()
        self._inference_pool.start()
        self._learner.start()
        self._stats_worker.start()

        # Wait for subprocess initialization to complete
        ready_timeout_s = 60.0
        if self._rollout_pool is not None and not self._rollout_pool.wait_ready(timeout=ready_timeout_s):
            raise RuntimeError("Rollout workers failed to initialize in time")
        if self._inference_pool is not None and not self._inference_pool.wait_ready(timeout=ready_timeout_s):
            raise RuntimeError("Inference workers failed to initialize in time")
        if self._learner is not None and not self._learner.wait_ready(timeout=ready_timeout_s):
            raise RuntimeError("Learner worker failed to initialize in time")
        if self._stats_worker is not None and not self._stats_worker.wait_ready(timeout=ready_timeout_s):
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

        if self._learner is not None:
            self._learner.join(timeout=timeout / 3)
            self._learner.terminate()
            self._logger.info('[EpisodicCollector] Learner worker stopped')

        if self._stats_worker is not None:
            self._stats_worker.join(timeout=timeout / 3)
            self._stats_worker.terminate()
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
