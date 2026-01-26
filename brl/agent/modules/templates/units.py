import torch
from torch import nn

from .vector import get_fc_layer, ResidualBlock, MLPLayer, MLPEncoder


class PositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim: int):
        super(PositionalEmbedding, self).__init__()
        self.embedding_dim = embedding_dim
        inv_freq = 1 / (10000 ** (torch.arange(0.0, embedding_dim, 2.0) / embedding_dim))  # (embedding_dim / 2)
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, pos_seq: torch.Tensor) -> torch.Tensor:
        sinusoid_inp = torch.outer(pos_seq, self.inv_freq)
        pos_embedding = torch.cat([sinusoid_inp.sin(), sinusoid_inp.cos()], dim=-1)
        return pos_embedding.unsqueeze(1)


class SelfAttention(nn.Module):
    def __init__(
            self,
            unit_stream_size: int,
            num_heads: int = 2,
            use_layer_norm: bool = True,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(unit_stream_size) if use_layer_norm else nn.Identity()
        self.activate = nn.SiLU()
        self.mha = nn.MultiheadAttention(
            embed_dim=unit_stream_size,
            num_heads=num_heads,
            add_bias_kv=True,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        mask = mask.to(torch.bool)
        x1 = x
        x1 = self.activate(self.norm(x1))
        x1 = self.mha(x1, x1, x1, key_padding_mask=mask)[0]
        x1 = x1.masked_fill(mask.unsqueeze(-1), 0.0)
        x = x + x1
        return x


class UnitTransformer(nn.Module):
    def __init__(
            self,
            input_dim: int,
            units_stream_size: int,
            transformer_num_heads: int = 2,
            transformer_num_layers: int = 2,
            resblocks_num_before: int = 1,
            resblocks_num_after: int = 1,
            inv_bottle_size: int = 2,
            use_layer_norm: bool = True,
    ):
        super().__init__()
        self._transformer_num_layers = transformer_num_layers
        self.fc_layer = get_fc_layer(input_dim, units_stream_size)
        self.pre_resblock = nn.Sequential(
            *[
                ResidualBlock(
                    units_stream_size,
                    use_layer_norm=use_layer_norm,
                    inv_bottle_size=inv_bottle_size,
                )
                for _ in range(resblocks_num_before)
            ]
        )
        self.transformers = nn.ModuleList(
            [
                SelfAttention(units_stream_size, transformer_num_heads, use_layer_norm=use_layer_norm)
                for _ in range(transformer_num_layers)
            ]
        )
        self.post_resblock = nn.Sequential(
            *[
                ResidualBlock(
                    units_stream_size,
                    use_layer_norm=use_layer_norm,
                    inv_bottle_size=inv_bottle_size,
                )
                for _ in range(resblocks_num_after)
            ]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(torch.bool)
        x = self.fc_layer(x)
        x = self.pre_resblock(x)
        for i in range(self._transformer_num_layers):
            x = self.transformers[i](x, mask)
        x = self.post_resblock(x)
        x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        return x


class UnitTransformerHeadless(nn.Module):
    def __init__(
            self,
            units_stream_size: int,
            transformer_num_heads: int = 2,
            transformer_num_layers: int = 2,
            resblocks_num_after: int = 1,
            inv_bottle_size: int = 2,
            use_layer_norm: bool = True,
    ):
        super().__init__()
        self._transformer_num_layers = transformer_num_layers
        self.transformers = nn.ModuleList(
            [
                SelfAttention(units_stream_size, transformer_num_heads, use_layer_norm=use_layer_norm)
                for _ in range(transformer_num_layers)
            ]
        )
        self.post_resblock = nn.Sequential(
            *[
                ResidualBlock(
                    units_stream_size,
                    use_layer_norm=use_layer_norm,
                    inv_bottle_size=inv_bottle_size,
                )
                for _ in range(resblocks_num_after)
            ]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.to(torch.bool)
        for i in range(self._transformer_num_layers):
            x = self.transformers[i](x, mask)
        x = self.post_resblock(x)
        x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        return x


class ToVector(nn.Module):
    def __init__(
            self,
            unit_stream_size,
            vector_stream_size,
            hidden_sizes,
    ):
        super().__init__()
        self.pre_mlp = MLPEncoder(unit_stream_size, hidden_sizes)
        self.post_mlp = MLPLayer(hidden_sizes[-1], vector_stream_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre_mlp(x)
        x = x.mean(dim=-2)
        x = self.post_mlp(x)
        return x


class PointerLogits(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(keys, query.unsqueeze(-1))
        return logits.squeeze(-1)
