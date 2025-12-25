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
            hidden_dim: int = 128,
            block_num: int = 2,
    ):
        super().__init__()
        self.encoder = MLPBlock(
            input_dim, hidden_dim,
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            DiscretePolicyHead(hidden_dim, action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embed = self.encoder(obs)
        logits = self.policy_head(embed)
        value = self.value_head(embed).squeeze(-1)
        return logits, value

