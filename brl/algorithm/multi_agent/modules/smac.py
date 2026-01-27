import torch
from torch import nn

from brl.agent.modules.heads import DiscretePolicyHead
from brl.agent.modules.templates import SimbaEncoder, SelfAttention, ResidualBlock, MLPLayer, PointerLogits


def masked_avg_pooling(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_scores = scores * mask.unsqueeze(-1)
    return masked_scores.sum(-2) / (mask.sum(-1, keepdim=True) + 1e-5)


class CatSelfEmbedding(nn.Module):
    def __init__(
            self,
            dim_own: int,
            dim_ally: int,
            dim_enemy: int,
            embed_size: int,
    ):
        super().__init__()
        self.dim_own = dim_own
        self.dim_ally = dim_ally
        self.dim_enemy = dim_enemy
        self.embed_size = embed_size

        self.own_embed = SimbaEncoder(dim_own, embed_size, 1, 2, True)
        self.ally_embed = SimbaEncoder(dim_own + dim_ally, embed_size, 1, 2, True)
        self.enemy_embed = SimbaEncoder(dim_own + dim_enemy, embed_size, 1, 2, True)

    def forward(
            self,
            feature_own: torch.Tensor,
            feature_allies: torch.Tensor,
            feature_enemies: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embed_own = self.own_embed(feature_own)
        embed_allies = self.ally_embed(torch.cat([
            feature_own.unsqueeze(-2).expand(-1, feature_allies.size(-2), -1), feature_allies
        ], -1))
        embed_enemies = self.enemy_embed(torch.cat([
            feature_own.unsqueeze(-2).expand(-1, feature_enemies.size(-2), -1), feature_enemies
        ], -1))
        return embed_own, embed_allies, embed_enemies


class SMACEncoder(nn.Module):
    def __init__(
            self,
            num_ally: int,
            num_enemy: int,
            dim_own: int,
            dim_ally: int,
            dim_enemy: int,
            hidden_dim: int,
    ):
        super().__init__()
        self.num_ally = num_ally
        self.num_enemy = num_enemy
        self.num_target = max([num_ally, num_enemy, 9])
        self.hidden_dim = hidden_dim
        self.token_dim = hidden_dim // 2

        self.unit_embedding = CatSelfEmbedding(dim_own, dim_ally, dim_enemy, self.token_dim)
        self.unit_transformer = SelfAttention(self.token_dim, use_layer_norm=False)
        self.post_encoder = ResidualBlock(self.hidden_dim)

    def forward(
            self,
            feature_own: torch.Tensor,
            feature_allies: torch.Tensor,
            feature_enemies: torch.Tensor,
            ally_mask: torch.Tensor,
            enemy_mask: torch.Tensor,
            medivac_mask: torch.Tensor,
    ):
        # [B, T, ...]
        ndim = feature_own.ndim
        B, T = feature_own.shape[:2]
        if ndim == 3:
            feature_own = feature_own.flatten(0, 1)
            feature_allies = feature_allies.flatten(0, 1)
            feature_enemies = feature_enemies.flatten(0, 1)
            ally_mask = ally_mask.flatten(0, 1)
            enemy_mask = enemy_mask.flatten(0, 1)
            medivac_mask = medivac_mask.flatten(0, 1)
        batch_size = feature_own.shape[0]
        # Unit Embed
        embed_own, embed_allies, embed_enemies = self.unit_embedding(feature_own, feature_allies, feature_enemies)
        embed_others = torch.cat([embed_allies, embed_enemies], dim=-2)
        mask_others = torch.cat([ally_mask, enemy_mask], dim=-1)
        # Transformer
        unit_embeds = self.unit_transformer(embed_others, ~mask_others)
        ally_attn, enemy_attn = unit_embeds.split([self.num_ally, self.num_enemy], dim=-2)
        medivac_mask = medivac_mask.to(dtype=torch.bool, device=unit_embeds.device)
        unit_pooled = masked_avg_pooling(unit_embeds, mask_others)
        # Target Selection
        if medivac_mask.ndim > 1:
            medivac_mask = medivac_mask.squeeze(-1)
        medivac_mask = medivac_mask.view(batch_size, 1, 1)
        target_embeds = torch.zeros(
            [batch_size, self.num_target, unit_embeds.shape[-1]],
            device=unit_embeds.device,
            dtype=unit_embeds.dtype,
        )
        ally_targets = target_embeds.clone()
        enemy_targets = target_embeds.clone()
        ally_targets[:, :self.num_ally] = ally_attn
        enemy_targets[:, :self.num_enemy] = enemy_attn
        target_embeds = torch.where(medivac_mask, ally_targets, enemy_targets)
        # To Vector
        self_embeds = torch.cat([embed_own, unit_pooled], dim=-1)
        self_embeds = self.post_encoder(self_embeds)
        if ndim == 3:
            self_embeds = self_embeds.reshape(B, T, -1)
            target_embeds = target_embeds.reshape(B, T, self.num_target, -1)
        return self_embeds, target_embeds


class SMACPolicyHead(nn.Module):
    def __init__(
            self,
            hidden_dim: int,
            target_dim: int,
            key_size: int,
            num_basic_action: int = 6,
    ):
        super().__init__()
        self.basic_action_head = nn.Sequential(
            ResidualBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            DiscretePolicyHead(hidden_dim, num_basic_action),
        )
        self.unit_query_head = nn.Sequential(
            ResidualBlock(hidden_dim),
            MLPLayer(hidden_dim, key_size),
        )
        self.unit_keys_head = nn.Sequential(
            MLPLayer(target_dim, target_dim),
            MLPLayer(target_dim, key_size),
        )
        self.pointer = PointerLogits()

    def forward(
            self,
            global_embeds: torch.Tensor,
            target_embeds: torch.Tensor,
    ):
        basic_action_logits = self.basic_action_head(global_embeds)
        unit_query = self.unit_query_head(global_embeds)
        unit_keys = self.unit_keys_head(target_embeds)
        unit_action_logits = self.pointer(unit_query, unit_keys)
        action_logits = torch.cat([basic_action_logits, unit_action_logits], dim=-1)
        return action_logits
