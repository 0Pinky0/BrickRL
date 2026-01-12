import torch
from torch import nn

from .templates import SimbaEncoder, DuelingQHead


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
            input_dim, hidden_dim, block_num, tail_layer_norm=True,
        )
        self.head = DuelingQHead(hidden_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.encoder(x)
        q_val = self.head(logits)
        return q_val
