import torch
from torch import nn
from torch.nn import functional as F


class QHead(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            action_dim: int,
    ):
        super().__init__()
        self.q_projection = nn.Linear(embed_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_projection(x)


class DuelingQHead(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            action_dim: int,
    ):
        super().__init__()
        self.v_projection = nn.Linear(embed_dim, 1)
        self.a_projection = nn.Linear(embed_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state_value = self.v_projection(x)
        advantages = self.a_projection(x)
        q_values = state_value + advantages - torch.mean(advantages, dim=-1, keepdim=True)
        return q_values


class HLGaussQHead(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            action_dim: int,
            num_bins: int,
            min_value: float,
            max_value: float,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.action_dim = action_dim
        self.q_projection = nn.Linear(embed_dim, action_dim * num_bins)
        self.register_buffer(
            'support',
            torch.linspace(
                min_value,
                max_value,
                num_bins + 1,
                dtype=torch.float32,
            ),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.q_projection(x).reshape(*x.shape[:-1], self.action_dim, self.num_bins)
        probs = F.softmax(logits, dim=-1)
        centers = (self.support[:-1] + self.support[1:]) / 2
        return torch.sum(probs * centers, dim=-1, keepdim=False), logits
