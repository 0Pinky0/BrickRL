import torch
import torch.nn.functional as F
from torch import nn


def get_activation_func(name: str, hidden_dim: int) -> nn.Module:
    if name == 'relu':
        return nn.ReLU(inplace=True)
    if name == 'tanh':
        return nn.Tanh()
    if name == 'leaky_relu':
        return nn.LeakyReLU(negative_slope=0.01, inplace=True)
    if name == 'elu':
        return nn.ELU(alpha=1.0, inplace=True)
    if name == 'prelu':
        return nn.PReLU(num_parameters=hidden_dim, init=0.25)
    raise ValueError(f'Unsupported activation: {name}')


class Hypernet(nn.Module):
    def __init__(
            self,
            input_dim: int,
            hidden_dim: int,
            main_input_dim: int,
            main_output_dim: int,
            activation_func: str,
            n_heads: int,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.main_input_dim = main_input_dim
        self.main_output_dim = main_output_dim
        output_dim = main_input_dim * main_output_dim
        self.multihead_nn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            get_activation_func(activation_func, hidden_dim),
            nn.Linear(hidden_dim, output_dim * n_heads),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.multihead_nn(x).view(
            [-1, self.main_input_dim, self.main_output_dim * self.n_heads]
        )


class Merger(nn.Module):
    def __init__(self, head: int, fea_dim: int):
        super().__init__()
        self.head = head
        if head > 1:
            self.weight = nn.Parameter(torch.Tensor(1, head, fea_dim).fill_(1.0))
            self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head > 1:
            return torch.sum(self.softmax(self.weight) * x, dim=1, keepdim=False)
        return torch.squeeze(x, dim=1)


class HPNEncoder(nn.Module):
    """HPN encoder for per-agent observations split into entity sequences.

    The encoder expects the caller to provide already-split tensors for move,
    enemy, ally, and own features, preserving the entity sequence structure.
    """
    def __init__(
            self,
            input_dim: int,
            hidden_dim: int,
            move_dim: int,
            enemy_feat_dim: int,
            ally_feat_dim: int,
            own_dim: int,
            n_enemies: int,
            n_allies: int,
            hpn_hyper_dim: int = 64,
            hpn_head_num: int = 1,
            hpn_hyper_activation: str = 'relu',
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.move_dim = int(move_dim)
        self.enemy_feat_dim = int(enemy_feat_dim)
        self.ally_feat_dim = int(ally_feat_dim)
        self.own_dim = int(own_dim)
        self.n_enemies = int(n_enemies)
        self.n_allies = int(n_allies)
        self.n_heads = int(hpn_head_num)

        self.obs_dim = (
            self.move_dim
            + self.enemy_feat_dim * self.n_enemies
            + self.ally_feat_dim * self.n_allies
            + self.own_dim
        )
        if self.obs_dim != self.input_dim:
            raise ValueError(
                f'HPNEncoder input_dim mismatch: expected {self.obs_dim}, got {self.input_dim}'
            )

        self.own_context_dim = self.move_dim + self.own_dim
        self.fc1_own = nn.Linear(self.own_context_dim, self.hidden_dim, bias=True)

        self.hyper_input_w_enemy = None
        if self.n_enemies > 0:
            self.hyper_input_w_enemy = Hypernet(
                input_dim=self.enemy_feat_dim,
                hidden_dim=hpn_hyper_dim,
                main_input_dim=self.enemy_feat_dim,
                main_output_dim=self.hidden_dim,
                activation_func=hpn_hyper_activation,
                n_heads=self.n_heads,
            )
        self.hyper_input_w_ally = None
        if self.n_allies > 0:
            self.hyper_input_w_ally = Hypernet(
                input_dim=self.ally_feat_dim,
                hidden_dim=hpn_hyper_dim,
                main_input_dim=self.ally_feat_dim,
                main_output_dim=self.hidden_dim,
                activation_func=hpn_hyper_activation,
                n_heads=self.n_heads,
            )

        self.unify_input_heads = Merger(self.n_heads, self.hidden_dim)

    def _encode_entities(
            self,
            entity_feats: torch.Tensor | None,
            hypernet: Hypernet | None,
            n_entities: int,
            batch_size: int,
            device: torch.device,
            dtype: torch.dtype,
    ) -> torch.Tensor:
        if n_entities == 0:
            return torch.zeros(
                batch_size, self.n_heads, self.hidden_dim, device=device, dtype=dtype
            )
        if hypernet is None or entity_feats is None:
            raise ValueError('Entity features or hypernet missing for non-zero entity count.')
        feat_dim = entity_feats.shape[-1]
        flat_feats = entity_feats.reshape(-1, feat_dim)
        weights = hypernet(flat_feats)
        embed = torch.matmul(flat_feats.unsqueeze(1), weights).view(
            batch_size, n_entities, self.n_heads, self.hidden_dim
        )
        return embed.sum(dim=1, keepdim=False)

    def forward(
            self,
            move_feats: torch.Tensor,
            enemy_feats: torch.Tensor,
            ally_feats: torch.Tensor,
            own_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Encode per-agent observations using HPN.

        Args:
            move_feats: [..., move_dim] movement features per agent.
            enemy_feats: [..., n_enemies, enemy_feat_dim] enemy features per agent.
            ally_feats: [..., n_allies, ally_feat_dim] ally features per agent.
            own_feats: [..., own_dim] own features per agent.

        Returns:
            Encoded embedding with shape [..., hidden_dim].
        """
        if move_feats.shape[-1] != self.move_dim:
            raise ValueError(
                f'HPNEncoder move_feats dim mismatch: expected {self.move_dim}, got {move_feats.shape[-1]}'
            )
        if own_feats.shape[-1] != self.own_dim:
            raise ValueError(
                f'HPNEncoder own_feats dim mismatch: expected {self.own_dim}, got {own_feats.shape[-1]}'
            )
        if enemy_feats.shape[-2:] != (self.n_enemies, self.enemy_feat_dim):
            raise ValueError(
                f'HPNEncoder enemy_feats dim mismatch: expected (..., {self.n_enemies}, {self.enemy_feat_dim}), '
                f'got {enemy_feats.shape}'
            )
        if ally_feats.shape[-2:] != (self.n_allies, self.ally_feat_dim):
            raise ValueError(
                f'HPNEncoder ally_feats dim mismatch: expected (..., {self.n_allies}, {self.ally_feat_dim}), '
                f'got {ally_feats.shape}'
            )
        lead_shape = own_feats.shape[:-1]
        own_context = torch.cat([move_feats, own_feats], dim=-1).reshape(-1, self.own_context_dim)
        enemy_feats = enemy_feats.reshape(-1, self.n_enemies, self.enemy_feat_dim)
        ally_feats = ally_feats.reshape(-1, self.n_allies, self.ally_feat_dim)

        batch_size = own_context.shape[0]
        device = own_context.device
        dtype = own_context.dtype

        embedding_own = self.fc1_own(own_context)
        embedding_enemies = self._encode_entities(
            enemy_feats, self.hyper_input_w_enemy, self.n_enemies, batch_size, device, dtype
        )
        embedding_allies = self._encode_entities(
            ally_feats, self.hyper_input_w_ally, self.n_allies, batch_size, device, dtype
        )
        embedding = embedding_own + self.unify_input_heads(embedding_enemies + embedding_allies)
        embedding = F.relu(embedding, inplace=True)
        return embedding.view(*lead_shape, self.hidden_dim)
