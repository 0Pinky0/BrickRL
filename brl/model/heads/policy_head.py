import torch
from torch import nn


class DiscretePolicyHead(nn.Module):
    """Simple linear policy head for discrete action spaces."""

    def __init__(self, embed_dim: int, action_dim: int):
        super().__init__()
        self.proj = nn.Linear(embed_dim, action_dim)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        # Returns unnormalized logits
        return self.proj(embeds)


class MaskedDiscretePolicyHead(nn.Module):
    """Policy head that applies an action mask (1=invalid) via large negative logits."""

    def __init__(self, embed_dim: int, action_dim: int):
        super().__init__()
        self.policy = DiscretePolicyHead(embed_dim, action_dim)

    def forward(self, embeds: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        logits = self.policy(embeds)
        logits = logits - action_mask.float() * 1e9
        return logits
