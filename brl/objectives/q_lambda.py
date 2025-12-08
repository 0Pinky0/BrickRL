import torch
from torch import Tensor
from typing import Union

Numeric = Union[float, Tensor]


def lambda_returns(
        rewards: Tensor,
        next_values: Tensor,
        dones: Tensor,
        gamma: float = 0.99,
        lambda_: float = 0.95,
) -> Tensor:
    """Estimates a multistep truncated lambda return from a trajectory."""
    rewards = rewards.float()
    dones = dones.float()
    next_values = next_values.to(dtype=rewards.dtype, device=rewards.device)

    returns = torch.empty_like(next_values)
    acc = next_values[-1]
    for idx in range(rewards.shape[-2] - 1, -1, -1):
        acc = rewards[idx] + gamma * (1 - dones[idx]) * (
                (1.0 - lambda_) * next_values[idx] + lambda_ * acc
        )
        returns[idx] = acc
    return returns


def q_lambda(
        rewards: Tensor,
        next_qs: Tensor,
        dones: Tensor,
        gamma: float = 0.99,
        lambda_: float = 0.95,
) -> Tensor:
    """Calculates Peng's or Watkins' Q(lambda) temporal difference error."""
    next_qs = next_qs.to(dtype=rewards.dtype, device=rewards.device)
    greedy_qs = torch.max(next_qs, dim=-1).values
    target_q = lambda_returns(rewards, greedy_qs, dones, gamma, lambda_)
    return target_q
