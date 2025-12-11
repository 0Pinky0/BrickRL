import torch
from torch import nn

from .modules import ResidualBlock, SimbaEncoder, HLGaussQHead


class DistributionalDQNModel(nn.Module):
    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
            num_bins: int = 21,
            min_value: float = -100,
            max_value: float = 100,
    ):
        super().__init__()
        self.encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.head = HLGaussQHead(
            hidden_dim,
            action_dim,
            num_bins,
            min_value,
            max_value,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.encoder(x)
        q_val, q_logits = self.head(logits)
        return q_val, q_logits
