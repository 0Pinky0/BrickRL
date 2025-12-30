import torch
from torch import nn

from .templates import SimbaEncoder, MLPBlock
from .heads import DiscretePolicyHead


class PPOModel(nn.Module):
    """Shared encoder with separate policy and value heads for PPO."""

    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            state_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
    ):
        super().__init__()
        self.policy_encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.value_encoder = SimbaEncoder(
            state_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.policy_head = nn.Sequential(
            # nn.Linear(hidden_dim, hidden_dim),
            # nn.ReLU(),
            DiscretePolicyHead(hidden_dim, action_dim),
        )
        self.value_head = nn.Sequential(
            # nn.Linear(hidden_dim, hidden_dim),
            # nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.policy_head(self.policy_encoder(obs))
        value = self.value_head(self.value_encoder(obs)).squeeze(-1)
        return logits, value

