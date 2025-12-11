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

    def forward_exploit(self, batch: TensorDict, **kwargs):
        observation = batch['observation']
        with torch.no_grad():
            # DQN inference
            q_values = self.model(observation['obs'])
            # Apply action mask
            avail_actions = observation['avail_actions'].to(self.device)
            actions = torch.argmax(q_values - avail_actions * 1e8, dim=-1)
        return {
            'action': actions,
        }

    def forward_explore(self, batch: TensorDict):
        observation = batch['observation']
        with torch.no_grad():
            q_values = self.model(observation['obs'])
            avail_actions = observation['avail_actions'].to(self.device)
            actions = torch.argmax(q_values - avail_actions * 1e8, dim=-1)
            # Produce random actions
            leading_size, action_size = avail_actions.shape[:-1], avail_actions.shape[-1]
            action_probs = avail_actions.float().view(-1, action_size)
            action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True)
            random_actions = torch.multinomial(action_probs, num_samples=1).reshape(*leading_size)
            # Select by epsilons
            epsilons = self._get_epsilons(leading_size[0]).unsqueeze(-1).expand_as(random_actions)
            random_probs = torch.rand(leading_size, device=self.device)
            actions = torch.where(
                random_probs < epsilons,
                random_actions,
                actions
            )
        return {
            'action': actions,
        }

    def _get_epsilons(self, n: int, eps: float = 0.4, alpha: float = 7.0):
        eps = torch.tensor(eps, device=self.device)
        ids = torch.arange(0, n, device=self.device)
        epsilons = eps ** (1 + ids / (n - 1) * alpha)
        return epsilons
