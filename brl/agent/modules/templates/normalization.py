from typing import Optional

import numpy as np
import torch
from torch import nn

from ...utils.running_mean_std import RunningMeanStd


class ObservationNormalizer(nn.Module):
    """
    Normalize observations using a running mean/variance.
    Statistics are updated in forward() only when the module is in training mode.
    """

    def __init__(self, observation_shape, epsilon: float = 1e-8, dtype=np.float32):
        super().__init__()
        self.obs_rms = RunningMeanStd(
            shape=(1,) + tuple(observation_shape),
            dtype=dtype,
        )
        self.epsilon = epsilon

    def _normalize_np(self, observations: np.ndarray) -> np.ndarray:
        return (observations - self.obs_rms.mean) / np.sqrt(
            self.obs_rms.var + self.epsilon
        )

    def forward(self, observations):
        if isinstance(observations, np.ndarray):
            if self.training:
                self.obs_rms.update(observations)
            return self._normalize_np(observations)

        if torch.is_tensor(observations):
            if self.training:
                self.obs_rms.update(observations.detach().cpu().numpy())
            mean = torch.as_tensor(
                self.obs_rms.mean, device=observations.device, dtype=observations.dtype
            )
            var = torch.as_tensor(
                self.obs_rms.var, device=observations.device, dtype=observations.dtype
            )
            return (observations - mean) / torch.sqrt(var + self.epsilon)

        raise TypeError("observations must be a numpy array or torch tensor")


class RewardNormalizer(nn.Module):
    """
    Scale rewards using the variance of a running estimate of discounted returns.
    In policy gradient methods, the update rule often involves the term ∇log ⁡π(a|s)⋅G_t, where G_t is the return from time t.
    Scaling G_t to have unit variance can be an effective variance reduction technique.

    Return statistics are updated in forward() only when the module is in training mode.
    """

    def __init__(
        self,
        gamma: float,
        g_max: float = 10.0,
        epsilon: float = 1e-8,
        dtype=np.float32,
    ):
        super().__init__()
        self.G = 0.0  # running estimate of the discounted return
        self.G_rms = RunningMeanStd(
            shape=1,
            dtype=dtype,
        )
        self.G_r_max = 0.0  # running-max
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon

    def _denominator(self) -> np.ndarray:
        var_denominator = np.sqrt(self.G_rms.var + self.epsilon)
        min_required_denominator = self.G_r_max / self.g_max
        return np.maximum(var_denominator, min_required_denominator)

    def _scale_reward_np(self, rewards: np.ndarray) -> np.ndarray:
        return rewards / self._denominator()

    @staticmethod
    def _to_numpy(x) -> Optional[np.ndarray]:
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            return x
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def forward(
        self,
        rewards,
        terminated: Optional[object] = None,
        truncated: Optional[object] = None,
        done: Optional[object] = None,
    ):
        rewards_np = self._to_numpy(rewards)
        done_np = self._to_numpy(done)

        if done_np is None:
            terminated_np = self._to_numpy(terminated)
            truncated_np = self._to_numpy(truncated)
            if terminated_np is not None or truncated_np is not None:
                terminated_np = (
                    np.zeros_like(rewards_np, dtype=np.float32)
                    if terminated_np is None
                    else terminated_np
                )
                truncated_np = (
                    np.zeros_like(rewards_np, dtype=np.float32)
                    if truncated_np is None
                    else truncated_np
                )
                done_np = np.logical_or(terminated_np, truncated_np)
            else:
                done_np = np.zeros_like(rewards_np, dtype=np.float32)

        if self.training:
            self.G = self.gamma * (1.0 - done_np) * self.G + rewards_np
            self.G_rms.update(self.G)
            self.G_r_max = max(self.G_r_max, float(np.max(np.abs(self.G))))

        if isinstance(rewards, np.ndarray):
            return self._scale_reward_np(rewards)

        if torch.is_tensor(rewards):
            denominator = torch.as_tensor(
                self._denominator(), device=rewards.device, dtype=rewards.dtype
            )
            return rewards / denominator

        raise TypeError("rewards must be a numpy array or torch tensor")
