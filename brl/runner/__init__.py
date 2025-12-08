"""
BrickRL Runner Module

High-throughput asynchronous RL runners inspired by Sample Factory.
"""
from .on_policy_runner import OnPolicyRunner
from .episodic_collector import (
    EpisodicCollector,
    EpisodicCollectorConfig,
    make_episodic_collector,
)
from .components import (
    SharedReplayBuffer,
    SharedModelWeights,
    BufferConfig,
    InferenceWorker,
    InferenceWorkerPool,
    InferenceWorkerConfig,
    RolloutWorker,
    RolloutWorkerPool,
    RolloutWorkerConfig,
    LearnerWorker,
    LearnerWorkerConfig,
    create_default_train_step,
)

__all__ = [
    # Legacy
    "OnPolicyRunner",
    # Episodic Collector
    "EpisodicCollector",
    "EpisodicCollectorConfig",
    "make_episodic_collector",
    # Components
    "SharedReplayBuffer",
    "SharedModelWeights",
    "BufferConfig",
    "InferenceWorker",
    "InferenceWorkerPool",
    "InferenceWorkerConfig",
    "RolloutWorker",
    "RolloutWorkerPool",
    "RolloutWorkerConfig",
    "LearnerWorker",
    "LearnerWorkerConfig",
    "create_default_train_step",
]
