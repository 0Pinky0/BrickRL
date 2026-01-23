"""
Adaptive Batch Controller for InferenceWorker

This module provides an adaptive batching strategy that automatically tunes
batch collection parameters based on runtime statistics.

Core idea:
- Monitor request arrival rate (λ requests/sec)
- Estimate optimal wait time based on arrival rate and target batch size
- Use exponential moving average to smooth estimates
- Balance between batch efficiency (GPU utilization) and latency

Key metrics:
- arrival_rate: Estimated requests per second
- queue_depth: Current pending requests
- batch_efficiency: actual_batch_size / max_batch_size
- wait_utilization: actual_wait_time / max_wait_time
"""

import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AdaptiveBatchConfig:
    """Configuration for adaptive batch controller."""
    # Initial parameters (will be adapted)
    initial_wait_time: float = 0.025  # 25ms initial max wait
    initial_min_batch_ratio: float = 0.33
    
    # Bounds for adaptation
    min_wait_time: float = 0.002  # 2ms minimum wait
    max_wait_time: float = 0.100  # 100ms maximum wait
    min_batch_ratio_lower: float = 0.1  # At least 10% of max batch
    min_batch_ratio_upper: float = 0.8  # At most 80% of max batch
    
    # Adaptation parameters
    ema_alpha: float = 0.1  # EMA smoothing factor (lower = smoother)
    adaptation_interval: float = 1.0  # How often to adapt (seconds)
    warmup_batches: int = 10  # Number of batches before starting adaptation
    
    # Target metrics
    target_batch_efficiency: float = 0.7  # Target 70% batch utilization
    target_wait_utilization: float = 0.5  # Target using 50% of max wait time
    
    # Latency vs throughput trade-off
    # Higher = prefer larger batches (better GPU efficiency)
    # Lower = prefer lower latency (faster response)
    latency_throughput_factor: float = 0.5
    # Multi-worker coordination
    num_workers: int = 1
    worker_rank: int = 0
    wait_time_jitter: float = 0.05
    min_batch_ratio_jitter: float = 0.05


@dataclass 
class BatchStatistics:
    """Statistics for a single batch collection."""
    batch_size: int
    max_batch_size: int
    collect_wait_time: float
    total_wait_time: float
    max_wait_time: float
    first_wait_time: float = 0.0
    queue_depth_at_start: int = 0
    timed_out: bool = False
    batch_full: bool = False
    
    @property
    def efficiency(self) -> float:
        return self.batch_size / max(1, self.max_batch_size)
    
    @property
    def wait_utilization(self) -> float:
        return self.collect_wait_time / max(0.001, self.max_wait_time)


@dataclass
class AdaptiveState:
    """Mutable state for the adaptive controller."""
    # Current adapted parameters
    current_wait_time: float = 0.025
    current_min_batch_ratio: float = 0.33
    
    # Estimated metrics (EMA smoothed)
    estimated_arrival_rate: float = 100.0  # requests/sec
    estimated_batch_efficiency: float = 0.5
    estimated_wait_utilization: float = 0.5
    estimated_queue_depth: float = 0.0
    estimated_full_ratio: float = 0.0
    estimated_timeout_ratio: float = 0.0
    
    # Timing
    last_adaptation_time: float = 0.0
    batch_count: int = 0
    
    # History for arrival rate estimation
    last_batch_time: float = 0.0
    last_batch_size: int = 0


class AdaptiveBatchController:
    """
    Controller that adaptively tunes batch collection parameters.
    
    The controller monitors batch statistics and adjusts:
    1. max_wait_time: How long to wait for requests
    2. min_batch_ratio: Minimum batch size before processing
    
    Algorithm:
    1. Estimate request arrival rate (λ) from batch size and wait time
    2. Compute optimal wait time to achieve target batch efficiency
    3. Adjust min_batch_ratio based on arrival rate variance
    
    For fast environments (high λ):
        - Reduce wait_time (requests arrive quickly)
        - Increase min_batch_ratio (can afford to wait for fuller batches)
    
    For slow environments (low λ):
        - Increase wait_time (need more time to collect requests)
        - Reduce min_batch_ratio (process smaller batches to reduce latency)
    """
    
    def __init__(
        self,
        max_batch_size: int,
        config: Optional[AdaptiveBatchConfig] = None,
    ):
        self.max_batch_size = max_batch_size
        self.config = config or AdaptiveBatchConfig()
        self._wait_time_jitter = 1.0
        self._min_ratio_jitter = 1.0
        if self.config.wait_time_jitter > 0 or self.config.min_batch_ratio_jitter > 0:
            seed = 99173 + int(self.config.worker_rank)
            rng = random.Random(seed)
            self._wait_time_jitter += rng.uniform(
                -self.config.wait_time_jitter,
                self.config.wait_time_jitter,
            )
            self._min_ratio_jitter += rng.uniform(
                -self.config.min_batch_ratio_jitter,
                self.config.min_batch_ratio_jitter,
            )
        
        now = time.perf_counter()
        self.state = AdaptiveState(
            current_wait_time=self.config.initial_wait_time,
            current_min_batch_ratio=self.config.initial_min_batch_ratio,
            last_adaptation_time=now,
            last_batch_time=now,
        )
    
    @property
    def max_wait_time(self) -> float:
        """Current max wait time."""
        return self.state.current_wait_time
    
    @property
    def min_batch_size(self) -> int:
        """Current minimum batch size."""
        return max(1, int(self.max_batch_size * self.state.current_min_batch_ratio))
    
    @property
    def min_batch_ratio(self) -> float:
        """Current min batch ratio."""
        return self.state.current_min_batch_ratio
    
    def update(self, stats: BatchStatistics) -> dict:
        """
        Update controller with batch statistics and potentially adapt parameters.
        
        Args:
            stats: Statistics from the last batch collection
            
        Returns:
            Dictionary with current state for logging
        """
        current_time = time.perf_counter()
        self.state.batch_count += 1
        
        # Update arrival rate estimate
        self._update_arrival_rate(stats, current_time)
        
        # Update EMA metrics
        alpha = self.config.ema_alpha
        self.state.estimated_batch_efficiency = (
            alpha * stats.efficiency + 
            (1 - alpha) * self.state.estimated_batch_efficiency
        )
        self.state.estimated_wait_utilization = (
            alpha * stats.wait_utilization + 
            (1 - alpha) * self.state.estimated_wait_utilization
        )
        self.state.estimated_queue_depth = (
            alpha * stats.queue_depth_at_start + 
            (1 - alpha) * self.state.estimated_queue_depth
        )
        self.state.estimated_full_ratio = (
            alpha * (1.0 if stats.batch_full else 0.0) +
            (1 - alpha) * self.state.estimated_full_ratio
        )
        self.state.estimated_timeout_ratio = (
            alpha * (1.0 if stats.timed_out else 0.0) +
            (1 - alpha) * self.state.estimated_timeout_ratio
        )
        
        # Check if we should adapt
        should_adapt = (
            self.state.batch_count >= self.config.warmup_batches and
            current_time - self.state.last_adaptation_time >= self.config.adaptation_interval
        )
        
        if should_adapt:
            self._adapt_parameters()
            self.state.last_adaptation_time = current_time
        
        return self._get_state_dict()
    
    def _update_arrival_rate(self, stats: BatchStatistics, current_time: float):
        """Estimate request arrival rate from batch statistics."""
        # Use total wait time (including the first request) to avoid
        # overestimating arrival rate under low traffic.
        total_wait_time = stats.total_wait_time
        if total_wait_time > 0.001:  # Avoid division by zero
            instantaneous_rate = stats.batch_size / total_wait_time
            # EMA update
            alpha = self.config.ema_alpha
            self.state.estimated_arrival_rate = (
                alpha * instantaneous_rate +
                (1 - alpha) * self.state.estimated_arrival_rate
            )
        
        self.state.last_batch_time = current_time
        self.state.last_batch_size = stats.batch_size
    
    def _adapt_parameters(self):
        """Adapt batch collection parameters based on current estimates."""
        cfg = self.config
        backlog_factor = min(
            1.0,
            self.state.estimated_queue_depth / max(1, self.max_batch_size),
        )
        
        # === Adapt wait_time ===
        # Goal: Set wait_time so that we expect to collect target_efficiency * max_batch_size requests
        worker_scale = math.sqrt(max(1, cfg.num_workers))
        target_batch_size = (cfg.target_batch_efficiency * self.max_batch_size) / worker_scale
        
        if self.state.estimated_arrival_rate > 0.1:  # Avoid division by tiny numbers
            # Time needed to collect target_batch_size requests
            optimal_wait_time = target_batch_size / self.state.estimated_arrival_rate
            
            # Apply latency-throughput trade-off factor
            # Higher factor = longer wait (more throughput-oriented)
            # Lower factor = shorter wait (more latency-oriented)
            adjusted_wait_time = optimal_wait_time * (0.5 + cfg.latency_throughput_factor)
        else:
            # Sparse traffic: keep waits short to avoid throttling throughput
            adjusted_wait_time = cfg.min_wait_time
        
        # Use wait utilization to nudge wait time (throughput-first)
        util_error = self.state.estimated_wait_utilization - cfg.target_wait_utilization
        # If we are waiting too much, shrink wait time to improve throughput
        util_adjust = 1.0 - 0.6 * util_error
        util_adjust = max(0.5, min(1.5, util_adjust))
        adjusted_wait_time *= util_adjust
        
        # Timeout pressure: reduce wait to avoid idle time
        timeout_pressure = self.state.estimated_timeout_ratio
        adjusted_wait_time *= (1.0 - 0.5 * timeout_pressure)
        
        # Full batches indicate high pressure; allow slightly longer waits
        full_pressure = self.state.estimated_full_ratio
        adjusted_wait_time *= (1.0 + 0.2 * full_pressure)
        
        # If backlog exists, shorten wait time to drain quickly
        if backlog_factor > 0:
            adjusted_wait_time *= (1.0 - 0.4 * backlog_factor)
        
        # Per-worker jitter to reduce synchronization across workers
        adjusted_wait_time *= self._wait_time_jitter
        
        # Smooth transition
        alpha = 0.3  # Slower adaptation for wait_time
        new_wait_time = (
            alpha * adjusted_wait_time + 
            (1 - alpha) * self.state.current_wait_time
        )
        
        # Clamp to bounds
        self.state.current_wait_time = max(
            cfg.min_wait_time,
            min(cfg.max_wait_time, new_wait_time)
        )
        
        # === Adapt min_batch_ratio ===
        # For high arrival rates: can use higher min_batch_ratio (requests come quickly)
        # For low arrival rates: use lower min_batch_ratio (don't wait too long for full batches)
        
        # Heuristic: expected batch size in current wait_time
        expected_batch_in_wait = self.state.estimated_arrival_rate * self.state.current_wait_time
        expected_ratio = expected_batch_in_wait / self.max_batch_size
        
        # Set min_batch_ratio slightly below expected to avoid frequent timeouts
        target_min_ratio = expected_ratio * 0.6  # 60% of expected
        # If backlog exists, raise the minimum to favor larger batches
        target_min_ratio += 0.3 * backlog_factor
        # Timeout pressure: allow smaller batches to avoid idle waiting
        target_min_ratio *= (1.0 - 0.7 * timeout_pressure)
        # Full batches: raise the minimum to keep large batches
        target_min_ratio += 0.2 * full_pressure
        # Per-worker jitter to reduce synchronization across workers
        target_min_ratio *= self._min_ratio_jitter
        
        # Also consider current efficiency
        if self.state.estimated_batch_efficiency > cfg.target_batch_efficiency:
            # We're getting good batches, can raise the minimum
            target_min_ratio = max(target_min_ratio, self.state.estimated_batch_efficiency * 0.7)
        elif self.state.estimated_batch_efficiency < cfg.target_batch_efficiency * 0.5:
            # Batches too small, lower the minimum to avoid waiting
            target_min_ratio = min(target_min_ratio, self.state.estimated_batch_efficiency * 1.2)
        
        # Smooth transition
        alpha = 0.2
        new_min_ratio = (
            alpha * target_min_ratio + 
            (1 - alpha) * self.state.current_min_batch_ratio
        )
        
        # Clamp to bounds
        self.state.current_min_batch_ratio = max(
            cfg.min_batch_ratio_lower,
            min(cfg.min_batch_ratio_upper, new_min_ratio)
        )
    
    def _get_state_dict(self) -> dict:
        """Get current state as dictionary for logging."""
        return {
            'adaptive_wait_time': self.state.current_wait_time,
            'adaptive_min_batch_ratio': self.state.current_min_batch_ratio,
            'adaptive_min_batch_size': self.min_batch_size,
            'estimated_arrival_rate': self.state.estimated_arrival_rate,
            'estimated_batch_efficiency': self.state.estimated_batch_efficiency,
            'estimated_wait_utilization': self.state.estimated_wait_utilization,
            'estimated_queue_depth': self.state.estimated_queue_depth,
            'estimated_full_ratio': self.state.estimated_full_ratio,
            'estimated_timeout_ratio': self.state.estimated_timeout_ratio,
        }
    
    def get_collection_params(self) -> tuple[float, int]:
        """
        Get current collection parameters.
        
        Returns:
            Tuple of (max_wait_time, min_batch_size)
        """
        return self.max_wait_time, self.min_batch_size
