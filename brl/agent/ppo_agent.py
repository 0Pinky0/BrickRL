from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical
from tensordict import TensorDict

from .agent_base import AgentBase
from ..model.ppo_model import PPOModel


class PPOAgent(AgentBase):
    """
    PPO Agent for discrete action spaces.
    Expects batch['observation'] (Tensor).
    Returns action, action_log_prob, value.
    """

    def __init__(
            self,
            model: PPOModel,
            device: torch.device,
    ):
        super().__init__(model, device)

    def _policy_value(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        obs = batch['observation']
        logits, value = self.model(obs)
        return logits, value

    def exploit(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        logits, value = self._policy_value(batch)
        action = torch.argmax(logits, dim=-1)
        action_probs = Categorical(logits=logits).log_prob(action)
        return {
            'action': action,
            'action_probs': action_probs,
        }

    def explore(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        with torch.inference_mode():
            logits, value = self._policy_value(batch)
            dist = Categorical(logits=logits)
            action = dist.sample()
            action_probs = dist.log_prob(action)
        return {
            'action': action,
            'action_probs': action_probs,
        }


