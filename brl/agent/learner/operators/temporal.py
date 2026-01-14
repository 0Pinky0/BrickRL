import torch
from torch import nn
from tensordict import TensorDict

from brl.agent.learner.operators.objective_base import Operator
from brl.agent.utils import lambda_returns, value_transform, value_inv_transform, masked_mean


class LambdaReturnsOperator(Operator):
    """
    Computes lambda returns (e.g., GAE) and advantages.
    Adds 'return' and 'advantage' to the batch.
    """

    def __init__(
        self,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        use_value_transform: bool = True,
        value_key: str = "value",
        next_value_key: str = "next_value",
        reward_key: str = "reward",
        terminated_key: str = "terminated",
        truncated_key: str = "truncated",
        valid_key: str = "valid",
    ):
        super().__init__()
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.use_value_transform = use_value_transform
        self.value_key = value_key
        self.next_value_key = next_value_key
        self.reward_key = reward_key
        self.terminated_key = terminated_key
        self.truncated_key = truncated_key
        self.valid_key = valid_key

    def forward(self, batch: TensorDict) -> tuple[TensorDict, None, dict[str, torch.Tensor]]:
        rewards = batch.get(self.reward_key)
        next_values = batch.get(self.next_value_key)
        terminated = batch.get(self.terminated_key)
        truncated = batch.get(self.truncated_key)
        valids = batch.get(self.valid_key)
        
        # Current values are needed for advantage calculation (return - value)
        curr_values = batch.get(self.value_key)

        with torch.no_grad():
            advantages = curr_values.detach()
            if self.use_value_transform:
                next_values = value_inv_transform(next_values)
                advantages = value_inv_transform(advantages)
            
            returns = lambda_returns(
                rewards,
                next_values,
                terminated,
                truncated,
                valids,
                gamma=self.gamma,
                lambda_=self.gae_lambda,
            )
            
            advantages = returns - advantages
            
            if self.use_value_transform:
                returns = value_transform(returns)
        
        batch.set("return", returns)
        batch.set("advantage", advantages)
        
        return batch, None, {}


class AdvantageNormalizationOperator(Operator):
    """
    Applies advantage normalization, optionally with ACME-style debiasing.
    """

    def __init__(
        self,
        advantage_normalization: bool = True,
        normalization_ema_tau: float = 0.995,
        advantage_key: str = "advantage",
        valid_key: str = "valid",
    ):
        super().__init__()
        self.advantage_normalization = advantage_normalization
        self.normalization_ema_tau = normalization_ema_tau
        self.advantage_key = advantage_key
        self.valid_key = valid_key

        if self.advantage_normalization:
            self.register_buffer('biased_advantage_scale', torch.tensor(0.0))
            self.register_buffer('ema_counter', torch.tensor(0.0))

    def forward(self, batch: TensorDict) -> tuple[TensorDict, None, dict[str, torch.Tensor]]:
        if not self.advantage_normalization:
            return batch, None, {}

        advantages = batch.get(self.advantage_key)
        valids = batch.get(self.valid_key)

        with torch.no_grad():
            # ACME-style Advantage Normalization
            batch_advantage_scale = masked_mean(torch.abs(advantages), valids)
            self.ema_counter = self.ema_counter + 1
            self.biased_advantage_scale = (
                    self.normalization_ema_tau * self.biased_advantage_scale +
                    (1.0 - self.normalization_ema_tau) * batch_advantage_scale
            )
            # Debias
            debias = 1.0 / (1.0 - self.normalization_ema_tau ** self.ema_counter)
            advantage_scale = self.biased_advantage_scale * debias
            
            # Apply normalization
            advantages = advantages / torch.maximum(
                advantage_scale,
                torch.tensor(1e-6, device=advantages.device)
            )
        
        batch.set(self.advantage_key, advantages)
        return batch, None, {}
