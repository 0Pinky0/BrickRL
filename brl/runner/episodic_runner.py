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

import torch
import torch.multiprocessing as mp
from torch import nn
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass, field
from gymnasium import Env
import time

from .components.shared_buffer import SharedReplayBuffer, SharedModelWeights, BufferConfig
from brl.runner.workers.inference_worker import InferenceWorkerPool
from brl.runner.workers.rollout_worker import RolloutWorkerPool, RolloutWorkerConfig
from .components.learner_worker import LearnerWorker, LearnerWorkerConfig, create_default_train_step
from tensordict import TensorDict


@dataclass
class EpisodicCollectorConfig:
    """Configuration for the episodic collector system."""

    # Buffer configuration
    num_trajectories: int = 64  # Total trajectory slots in buffer
    max_episode_steps: int = 200  # Maximum steps per episode

    # Worker counts
    num_inference_workers: int = 2  # Number of inference worker processes
    num_rollout_workers: int = 8  # Number of rollout worker processes

    # Inference configuration
    inference_devices: List[str] = field(default_factory=lambda: ["cpu"])
    inference_batch_timeout: float = 0.01  # Seconds to wait for batch
    inference_weight_sync_interval: int = 10  # Sync weights every N batches
    max_inference_batch_size: int = 32

    # Rollout configuration
    rollout_inference_timeout: float = 1.0  # Timeout for inference requests

    # Learner configuration
    learner_batch_size: int = 32  # Trajectories per training batch
    learner_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    weight_update_interval: int = 1  # Update shared weights every N batches
    learner_log_interval: int = 10  # Log every N batches
    learner_collection_timeout: float = 1.0

    # System configuration
    buffer_device: str = "cpu"  # Device for shared buffer


class EpisodicCollector:
    """
    Main orchestrator for episodic data collection and training.

    This class manages the lifecycle of all worker processes and
    provides a simple interface for RL training.

    Usage:
        >>> config = EpisodicCollectorConfig(
        ...     num_trajectories=64,
        ...     num_rollout_workers=8,
        ... )
        >>>
        >>> def env_creator():
        ...     return gym.make("CartPole-v1")
        >>>
        >>> model = MyModel()
        >>> optimizer = torch.optim.Adam(model.parameters())
        >>>
        >>> def loss_fn(model, batch, mask):
        ...     # Your loss computation here
        ...     return loss
        >>>
        >>> collector = EpisodicCollector(
        ...     config=config,
        ...     env_creator=env_creator,
        ...     model=model,
        ...     optimizer=optimizer,
        ...     loss_fn=loss_fn,
        ... )
        >>>
        >>> with collector:
        ...     collector.train(num_batches=1000)
    """

    def __init__(
            self,
            config: EpisodicCollectorConfig,
            env_creator: Callable[[], Env],
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            loss_fn: Callable[[nn.Module, TensorDict, torch.Tensor], torch.Tensor],
            model_factory: Optional[Callable[[], nn.Module]] = None,
            train_step_fn: Optional[Callable] = None,
            max_grad_norm: Optional[float] = None,
    ):
        """
        Initialize the episodic collector.

        Args:
            config: Collector configuration
            env_creator: Factory function to create environments
            model: Model to train (main copy)
            optimizer: Optimizer for training
            loss_fn: Loss function(model, batch, valid_mask) -> loss
            model_factory: Optional factory for inference worker models
                          (defaults to copying from main model)
            train_step_fn: Optional custom training step function
            max_grad_norm: Optional gradient clipping norm
        """
        self.config = config
        self.env_creator = env_creator
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.max_grad_norm = max_grad_norm

        # Set multiprocessing start method
        try:
            mp.set_start_method('spawn', force=False)
        except RuntimeError:
            pass  # Already set

        # Model factory for inference workers
        if model_factory is not None:
            self._model_factory = model_factory
        else:
            # Create factory from model state
            model_class = type(model)
            # Store model kwargs if available
            model_state = model.state_dict()

            def default_factory():
                # Create new instance with same architecture
                new_model = model_class.__new__(model_class)
                # Try to initialize - this might fail for some models
                # In that case, user should provide model_factory
                try:
                    new_model.__init__()
                except TypeError:
                    raise ValueError(
                        "Could not auto-create model factory. "
                        "Please provide model_factory argument."
                    )
                new_model.load_state_dict(model_state)
                return new_model

            self._model_factory = default_factory

        # Training step function
        if train_step_fn is not None:
            self._train_step_fn = train_step_fn
        else:
            self._train_step_fn = create_default_train_step(
                optimizer, loss_fn, max_grad_norm
            )

        # Components (created on start)
        self._shared_buffer: Optional[SharedReplayBuffer] = None
        self._shared_weights: Optional[SharedModelWeights] = None
        self._inference_pool: Optional[InferenceWorkerPool] = None
        self._rollout_pool: Optional[RolloutWorkerPool] = None
        self._learner: Optional[LearnerWorker] = None
        self._shutdown_event: Optional[mp.Event] = None

        # State
        self._started = False
        self._start_time = None

    def start(self):
        """Start all worker processes."""
        if self._started:
            return

        print("[EpisodicCollector] Starting...")

        # Create shutdown event
        self._shutdown_event = mp.Event()

        # Create shared buffer
        buffer_config = BufferConfig(
            num_trajectories=self.config.num_trajectories,
            max_episode_steps=self.config.max_episode_steps,
            device=self.config.buffer_device,
        )
        self._shared_buffer = SharedReplayBuffer(
            config=buffer_config,
            env_creator=self.env_creator,
        )
        print(f"[EpisodicCollector] Created shared buffer "
              f"({self.config.num_trajectories} trajectories, "
              f"max {self.config.max_episode_steps} steps)")

        # Create shared weights
        self._shared_weights = SharedModelWeights(self.model)
        print("[EpisodicCollector] Created shared model weights")

        # Create inference worker pool
        self._inference_pool = InferenceWorkerPool(
            num_workers=self.config.num_inference_workers,
            model_factory=self._model_factory,
            shared_weights=self._shared_weights,
            devices=self.config.inference_devices,
            batch_timeout=self.config.inference_batch_timeout,
            weight_sync_interval=self.config.inference_weight_sync_interval,
            max_batch_size=self.config.max_inference_batch_size,
        )
        self._inference_pool.start()
        print(f"[EpisodicCollector] Started {self.config.num_inference_workers} "
              f"inference workers on {self.config.inference_devices}")

        # Create rollout worker pool
        self._rollout_pool = RolloutWorkerPool(
            num_workers=self.config.num_rollout_workers,
            num_trajectories=self.config.num_trajectories,
            env_creator=self.env_creator,
            shared_buffer=self._shared_buffer,
            inference_pool=self._inference_pool,
            inference_timeout=self.config.rollout_inference_timeout,
        )
        self._rollout_pool.start()
        print(f"[EpisodicCollector] Started {self.config.num_rollout_workers} "
              f"rollout workers with {self.config.num_trajectories} trajectories")

        # Create learner worker
        learner_config = LearnerWorkerConfig(
            batch_size=self.config.learner_batch_size,
            device=self.config.learner_device,
            weight_update_interval=self.config.weight_update_interval,
            log_interval=self.config.learner_log_interval,
            collection_timeout=self.config.learner_collection_timeout,
        )
        self._learner = LearnerWorker(
            config=learner_config,
            model=self.model,
            shared_buffer=self._shared_buffer,
            shared_weights=self._shared_weights,
            ready_queue=self._rollout_pool.ready_queue,
            train_step_fn=self._train_step_fn,
            shutdown_event=self._shutdown_event,
        )
        print(f"[EpisodicCollector] Created learner worker on {self.config.learner_device}")

        self._started = True
        self._start_time = time.time()
        print("[EpisodicCollector] All components ready!")

    def shutdown(self, timeout: float = 10.0):
        """Shutdown all worker processes."""
        if not self._started:
            return

        print("[EpisodicCollector] Shutting down...")

        # Signal shutdown
        if self._shutdown_event is not None:
            self._shutdown_event.set()

        # Shutdown in order: rollout -> inference -> learner
        if self._rollout_pool is not None:
            self._rollout_pool.shutdown(timeout=timeout / 3)
            print("[EpisodicCollector] Rollout workers stopped")

        if self._inference_pool is not None:
            self._inference_pool.shutdown(timeout=timeout / 3)
            print("[EpisodicCollector] Inference workers stopped")

        if self._learner is not None:
            self._learner.terminate()
            print("[EpisodicCollector] Learner worker stopped")

        self._started = False

        elapsed = time.time() - self._start_time if self._start_time else 0
        print(f"[EpisodicCollector] Shutdown complete (ran for {elapsed:.1f}s)")

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
        return False

    def train(
            self,
            num_batches: Optional[int] = None,
            num_episodes: Optional[int] = None,
            num_steps: Optional[int] = None,
            max_time: Optional[float] = None,
            callback: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ):
        """
        Run training loop.

        Args:
            num_batches: Stop after this many training batches
            num_episodes: Stop after this many episodes
            num_steps: Stop after this many environment steps
            max_time: Stop after this many seconds
            callback: Optional callback(stats) -> should_continue
                     Return False to stop training

        At least one stopping condition must be specified.
        """
        if not self._started:
            raise RuntimeError("Collector not started. Call start() first.")

        if all(x is None for x in [num_batches, num_episodes, num_steps, max_time]):
            raise ValueError("Must specify at least one stopping condition")

        print(f"[EpisodicCollector] Starting training loop...")

        # Start learner in current process
        # (could also run in subprocess with self._learner.start())
        self._learner.start_inline()

    def train_async(self):
        """
        Start training in a separate process.

        Call get_stats() to check progress.
        """
        if not self._started:
            raise RuntimeError("Collector not started. Call start() first.")

        self._learner.start()

    def get_stats(self) -> Dict[str, Any]:
        """Get current training statistics."""
        stats = {
            "elapsed_time_s": time.time() - self._start_time if self._start_time else 0,
        }

        if self._learner is not None:
            stats.update(self._learner.get_stats())

        return stats

    def get_model(self) -> nn.Module:
        """Get the trained model."""
        return self.model


# Convenience function for simple setup
def make_episodic_collector(
        env_creator: Callable[[], Env],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[nn.Module, TensorDict, torch.Tensor], torch.Tensor],
        num_trajectories: int = 64,
        num_rollout_workers: int = 8,
        num_inference_workers: int = 2,
        max_episode_steps: int = 200,
        learner_batch_size: int = 32,
        **kwargs,
) -> EpisodicCollector:
    """
    Create an episodic collector with sensible defaults.

    Args:
        env_creator: Factory function to create environments
        model: Model to train
        optimizer: Optimizer for training
        loss_fn: Loss function(model, batch, valid_mask) -> loss
        num_trajectories: Total trajectory slots in buffer
        num_rollout_workers: Number of rollout worker processes
        num_inference_workers: Number of inference worker processes
        max_episode_steps: Maximum steps per episode
        learner_batch_size: Trajectories per training batch
        **kwargs: Additional arguments passed to EpisodicCollectorConfig

    Returns:
        Configured EpisodicCollector instance
    """
    config = EpisodicCollectorConfig(
        num_trajectories=num_trajectories,
        num_rollout_workers=num_rollout_workers,
        num_inference_workers=num_inference_workers,
        max_episode_steps=max_episode_steps,
        learner_batch_size=learner_batch_size,
        **kwargs,
    )

    return EpisodicCollector(
        config=config,
        env_creator=env_creator,
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
    )
