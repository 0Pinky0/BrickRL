import torch
from torch import nn
from torch.nn import functional as F


class HLGaussValueHead(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            num_bins: int,
            min_value: float,
            max_value: float,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.value_projection = nn.Linear(embed_dim, num_bins)
        self.register_buffer(
            'support',
            torch.linspace(
                min_value,
                max_value,
                num_bins + 1,
                dtype=torch.float32,
            ),
        )

    def transform_to_probs(self, target: torch.Tensor) -> torch.Tensor:
        cdf_evals = torch.special.erf(
            (self.support.unsqueeze(0).unsqueeze(0) - target.unsqueeze(-1)) / (torch.sqrt(torch.tensor(2.0)) * 0.75)
        )
        z = cdf_evals[..., -1] - cdf_evals[..., 0]
        bin_probs = cdf_evals[..., 1:] - cdf_evals[..., :-1]
        return bin_probs / z.unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.value_projection(x)
        probs = F.softmax(logits, dim=-1)
        centers = (self.support[:-1] + self.support[1:]) / 2
        return torch.sum(probs * centers, dim=-1, keepdim=False), logits


class QHead(nn.Module):
    def __init__(
            self,
            embed_dim: int,
            action_dim: int,
            dueling: bool = False,
    ):
        super().__init__()
        self.q_projection = nn.Linear(embed_dim, action_dim)
        self.dueling = dueling
        if self.dueling:
            self.v_projection = nn.Linear(embed_dim, 1)

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        q_values = self.q_projection(embeds)
        if self.dueling:
            state_value = self.v_projection(embeds)
            q_values = state_value + q_values - torch.mean(q_values, dim=-1, keepdim=True)
        return q_values


class MaskedQHead(QHead):
    def __init__(
            self,
            embed_dim: int,
            action_dim: int,
            dueling: bool = False,
    ):
        super().__init__(embed_dim, action_dim, dueling)
        self.q_projection = nn.Linear(embed_dim, action_dim)
        self.dueling = dueling
        if self.dueling:
            self.v_projection = nn.Linear(embed_dim, 1)

    def forward(self, embeds: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        q_values = super().forward(embeds)
        q_values = q_values - action_mask.float() * 1e9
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
