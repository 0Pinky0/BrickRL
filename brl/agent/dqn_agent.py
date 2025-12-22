from typing import Any

import torch
from tensordict import TensorDict
from torch import nn, Tensor
from torch.distributions import Categorical

from .agent_base import AgentBase
from ..model.modules import SimbaEncoder
from ..model.heads import QHead


class DQNModel(nn.Module):
    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
            dueling: bool = True,
    ):
        super().__init__()
        self.encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.head = QHead(hidden_dim, action_dim, dueling)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.encoder(x)
        q_values = self.head(logits)
        return q_values


class DQNAgent(AgentBase):
    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
    ):
        super().__init__(model, device)

    def get_q_values(self, batch: TensorDict) -> torch.Tensor:
        observation = batch['observation']
        q_values = self.model(observation)
        return q_values

    @staticmethod
    def sample_action_from_q(q_values: torch.Tensor, epsilons: torch.Tensor | float) -> tuple[Tensor, Tensor]:
        """Epsilon Greedy"""
        num_actions = q_values.shape[-1]
        greedy_actions = torch.argmax(q_values, dim=-1, keepdim=True)
        # Produce random actions
        action_probs = epsilons / torch.full_like(q_values, num_actions, device=q_values.device)
        action_probs.scatter_(-1, greedy_actions, 1 - epsilons + epsilons / num_actions)
        action_dist = Categorical(probs=action_probs)
        actions = action_dist.sample()
        return actions, action_probs

    # @staticmethod
    # def sample_action_from_q(q_values: torch.Tensor, epsilons: torch.Tensor | float) -> tuple[Tensor, Tensor]:
    #     """Soft Q"""
    #     action_dist = Categorical(logits=q_values)
    #     action_probs = action_dist.probs
    #     actions = action_dist.sample()
    #     return actions, action_probs

    def exploit(self, batch: TensorDict, **kwargs):
        with torch.inference_mode():
            # DQN inference
            q_values = self.get_q_values(batch)
            actions, action_probs = self.sample_action_from_q(q_values, 0.0)
        return {
            'action': actions,
        }

    def explore(self, batch: TensorDict, **kwargs):
        with torch.inference_mode():
            epsilons = 0.05
            q_values = self.get_q_values(batch)
            actions, action_probs = self.sample_action_from_q(q_values, epsilons)
        return {
            'action': actions,
        }

    def _get_epsilons(self, n: int, eps: float = 0.4, alpha: float = 7.0):
        eps = torch.tensor(eps, device=self.device)
        ids = torch.arange(0, n, device=self.device)
        epsilons = eps ** (1 + ids / (n - 1) * alpha)
        return epsilons
