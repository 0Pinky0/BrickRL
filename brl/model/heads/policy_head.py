import torch
from torch import nn


class DiscretePolicyHead(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        pass


class MaskedDiscretePolicyHead(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, embeds: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        pass
