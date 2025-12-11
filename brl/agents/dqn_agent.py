import torch
from tensordict import TensorDict
from torch import nn

from .agent_base import AgentBase
from ..models.modules import SimbaEncoder, DuelingQHead


class DQNModel(nn.Module):
    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
    ):
        super().__init__()
        self.encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.head = DuelingQHead(hidden_dim, action_dim)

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

    def exploit(self, batch: TensorDict, **kwargs):
        observation = batch['observation']
        with torch.no_grad():
            # DQN inference
            q_values = self.model(observation)
            actions = torch.argmax(q_values, dim=-1)
        return {
            'action': actions,
        }

    def explore(self, batch: TensorDict, **kwargs):
        observation = batch['observation']
        with torch.no_grad():
            epsilons = 0.4
            q_values = self.model(observation)
            greedy_actions = torch.argmax(q_values, dim=-1, keepdim=True)
            num_actions = q_values.shape[-1]
            # Produce random actions
            action_probs = torch.full_like(q_values, epsilons / num_actions, device=self.device)
            action_probs.scatter_(-1, greedy_actions, 1 - epsilons + epsilons / num_actions)
            actions = torch.multinomial(action_probs, num_samples=1).squeeze(-1)
        return {
            'action': actions,
        }

    def _get_epsilons(self, n: int, eps: float = 0.4, alpha: float = 7.0):
        eps = torch.tensor(eps, device=self.device)
        ids = torch.arange(0, n, device=self.device)
        epsilons = eps ** (1 + ids / (n - 1) * alpha)
        return epsilons
