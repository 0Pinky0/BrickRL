import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical

from ...agent.agent_base import BRLAgent
from ...agent.modules.heads import DiscretePolicyHead, HLGaussValueHead
from ...agent.modules.templates import SimbaEncoder
from ...agent.utils import value_transform, value_inv_transform, masked_reduce, lambda_returns


def _get_activation_func(name: str, hidden_dim: int) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "tanh":
        return nn.Tanh()
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01, inplace=True)
    if name == "elu":
        return nn.ELU(alpha=1.0, inplace=True)
    if name == "prelu":
        return nn.PReLU(num_parameters=hidden_dim, init=0.25)
    raise ValueError(f"Unsupported activation: {name}")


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
            _get_activation_func(activation_func, hidden_dim),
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
            hpn_hyper_activation: str = "relu",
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
                f"HPNEncoder input_dim mismatch: expected {self.obs_dim}, got {self.input_dim}"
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

    @staticmethod
    def _is_obs_dict(obs) -> bool:
        return isinstance(obs, (dict, TensorDict))

    def _split_flat_obs(self, obs_flat: torch.Tensor):
        start = 0
        end = start + self.move_dim
        move_feats = obs_flat[:, start:end] if self.move_dim > 0 else obs_flat.new_zeros(obs_flat.shape[0], 0)
        start = end

        end = start + self.n_enemies * self.enemy_feat_dim
        enemy_feats = obs_flat[:, start:end]
        start = end

        end = start + self.n_allies * self.ally_feat_dim
        ally_feats = obs_flat[:, start:end]
        start = end

        own_feats = obs_flat[:, start:start + self.own_dim]
        return move_feats, enemy_feats, ally_feats, own_feats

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
            raise ValueError("Entity features or hypernet missing for non-zero entity count.")
        feat_dim = entity_feats.shape[-1]
        flat_feats = entity_feats.reshape(-1, feat_dim)
        weights = hypernet(flat_feats)  # [B * n_entities, feat_dim, hidden_dim * n_heads]
        embed = torch.matmul(flat_feats.unsqueeze(1), weights).view(
            batch_size, n_entities, self.n_heads, self.hidden_dim
        )
        return embed.sum(dim=1, keepdim=False)

    def forward(self, obs: torch.Tensor | TensorDict | dict) -> torch.Tensor:
        if self._is_obs_dict(obs):
            move_feats = obs.get("move_feats") if hasattr(obs, "get") else obs["move_feats"]
            enemy_feats = obs.get("enemy_feats") if hasattr(obs, "get") else obs["enemy_feats"]
            ally_feats = obs.get("ally_feats") if hasattr(obs, "get") else obs["ally_feats"]
            own_feats = obs.get("own_feats") if hasattr(obs, "get") else obs["own_feats"]
            if move_feats is None or enemy_feats is None or ally_feats is None or own_feats is None:
                raise KeyError("HPNEncoder expects move_feats/enemy_feats/ally_feats/own_feats in obs dict.")
            if "timestep" in obs:
                timestep = obs.get("timestep") if hasattr(obs, "get") else obs["timestep"]
                own_feats = torch.cat([own_feats, timestep], dim=-1)
            lead_shape = own_feats.shape[:-1]
            own_context = torch.cat([move_feats, own_feats], dim=-1).reshape(-1, self.own_context_dim)
            enemy_feats = enemy_feats.reshape(-1, self.n_enemies, self.enemy_feat_dim)
            ally_feats = ally_feats.reshape(-1, self.n_allies, self.ally_feat_dim)
        else:
            if obs.shape[-1] != self.input_dim:
                raise ValueError(
                    f"HPNEncoder obs dim mismatch: expected {self.input_dim}, got {obs.shape[-1]}"
                )
            lead_shape = obs.shape[:-1]
            obs_flat = obs.reshape(-1, obs.shape[-1])
            move_feats, enemy_flat, ally_flat, own_feats = self._split_flat_obs(obs_flat)
            own_context = torch.cat([move_feats, own_feats], dim=-1)
            enemy_feats = enemy_flat.reshape(-1, self.n_enemies, self.enemy_feat_dim)
            ally_feats = ally_flat.reshape(-1, self.n_allies, self.ally_feat_dim)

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


class HPNMAPPOModel(nn.Module):
    """Shared encoder with separate policy and value heads for PPO (HPN encoder)."""

    def __init__(
            self,
            input_dim: int,
            state_dim: int,
            action_dim: int,
            move_dim: int,
            enemy_feat_dim: int,
            ally_feat_dim: int,
            n_enemies: int,
            n_allies: int,
            own_dim: int,
            hidden_dim: int = 128,
            hpn_hyper_dim: int = 64,
            hpn_head_num: int = 1,
            hpn_hyper_activation: str = "relu",
    ):
        super().__init__()
        self.policy_encoder = HPNEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            move_dim=move_dim,
            enemy_feat_dim=enemy_feat_dim,
            ally_feat_dim=ally_feat_dim,
            own_dim=own_dim,
            n_enemies=n_enemies,
            n_allies=n_allies,
            hpn_hyper_dim=hpn_hyper_dim,
            hpn_head_num=hpn_head_num,
            hpn_hyper_activation=hpn_hyper_activation,
        )
        self.value_encoder = SimbaEncoder(
            state_dim, hidden_dim, 2, tail_layer_norm=True
        )

        self.policy_rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.policy_rnn_norm = nn.LayerNorm(hidden_dim)
        self.value_rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.value_rnn_norm = nn.LayerNorm(hidden_dim)

        self.policy_neck = SimbaEncoder(hidden_dim * 2, hidden_dim, 1, tail_layer_norm=True)
        self.policy_head = DiscretePolicyHead(hidden_dim, action_dim)
        self.value_neck = SimbaEncoder(hidden_dim * 2, hidden_dim, 1, tail_layer_norm=True)
        self.value_head = HLGaussValueHead(hidden_dim, 51, -50, 50)

    def forward_policy(
            self,
            obs: torch.Tensor,
            avail_actions: torch.Tensor,
            global_obs: torch.Tensor,
            policy_state: torch.Tensor,
            value_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        policy_embeds = self.policy_encoder(obs)
        policy_rnn_embeds, policy_state = self.policy_rnn(policy_embeds.unsqueeze(1), policy_state.unsqueeze(0))
        policy_rnn_embeds, policy_state = policy_rnn_embeds.squeeze(1), policy_state.squeeze(0)
        policy_rnn_embeds = self.policy_rnn_norm(policy_rnn_embeds)
        policy_embeds = torch.cat((policy_embeds, policy_rnn_embeds), dim=-1)

        value_embeds = self.value_encoder(global_obs)
        value_embeds, value_state = self.value_rnn(value_embeds.unsqueeze(1), value_state.unsqueeze(0))
        value_embeds, value_state = value_embeds.squeeze(1), value_state.squeeze(0)

        logits = self.policy_head(self.policy_neck(policy_embeds))
        logits -= (1.0 - avail_actions.float()) * 1e8
        return logits, policy_state, value_state

    def forward(
            self,
            obs: torch.Tensor,
            avail_actions: torch.Tensor,
            global_obs: torch.Tensor,
            policy_state: torch.Tensor,
            value_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        policy_embeds = self.policy_encoder(obs)
        policy_rnn_embeds, policy_state = self.policy_rnn(policy_embeds, policy_state)
        policy_rnn_embeds = self.policy_rnn_norm(policy_rnn_embeds)
        policy_embeds = torch.cat((policy_embeds, policy_rnn_embeds), dim=-1)

        value_embeds = self.value_encoder(global_obs)
        value_rnn_embeds, value_state = self.value_rnn(value_embeds, value_state)
        value_rnn_embeds = self.value_rnn_norm(value_rnn_embeds)
        value_embeds = torch.cat((value_embeds, value_rnn_embeds), dim=-1)

        logits = self.policy_head(self.policy_neck(policy_embeds))
        logits -= (1.0 - avail_actions.float()) * 1e8
        value, value_logits = self.value_head(self.value_neck(value_embeds))
        return logits, value, value_logits, policy_state, value_state

    def value_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_probs = self.value_head.transform_to_probs(target)
        value_loss = F.cross_entropy(logits.transpose(-1, -2), target_probs.transpose(-1, -2), reduction='none')
        return value_loss


class HPNMAPPOAgent(BRLAgent):
    model: HPNMAPPOModel

    def __init__(
            self,
            input_dim: int,
            state_dim: int,
            action_dim: int,
            n_agents: int,
            burn_in_length: int,
            move_dim: int,
            enemy_feat_dim: int,
            ally_feat_dim: int,
            n_enemies: int,
            own_dim: int | None = None,
            n_allies: int | None = None,
            gamma: float = 0.99,
            gae_lambda: float = 0.95,
            clip_ratio: float = 0.2,
            entropy_coef: float = 0.01,
            advantage_normalization: bool = True,
            normalization_ema_tau: float = 0.995,
            use_dual_clip: bool = False,
            dual_clip_ratio: float = 3.0,
            use_value_transform: bool = False,
            hidden_dim: int = 128,
            hpn_hyper_dim: int = 64,
            hpn_head_num: int = 1,
            hpn_hyper_activation: str = "relu",
    ):
        if n_allies is None:
            n_allies = max(0, int(n_agents) - 1)
        if own_dim is None:
            expected = int(move_dim) + int(enemy_feat_dim) * int(n_enemies) + int(ally_feat_dim) * int(n_allies)
            own_dim = int(input_dim) - expected
            if own_dim <= 0:
                raise ValueError(
                    "own_dim cannot be inferred from input_dim. "
                    f"input_dim={input_dim}, expected_prefix={expected}, own_dim={own_dim}"
                )
        model = HPNMAPPOModel(
            input_dim=input_dim,
            state_dim=state_dim,
            action_dim=action_dim,
            move_dim=move_dim,
            enemy_feat_dim=enemy_feat_dim,
            ally_feat_dim=ally_feat_dim,
            n_enemies=n_enemies,
            n_allies=n_allies,
            own_dim=own_dim,
            hidden_dim=hidden_dim,
            hpn_hyper_dim=hpn_hyper_dim,
            hpn_head_num=hpn_head_num,
            hpn_hyper_activation=hpn_hyper_activation,
        )
        self.n_agents = n_agents
        self.rnn_state_dim = hidden_dim
        self.burn_in_length = burn_in_length
        super().__init__(model)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.advantage_normalization = advantage_normalization
        self.use_value_transform = use_value_transform
        self.normalization_ema_tau = normalization_ema_tau
        self.use_dual_clip = use_dual_clip
        self.dual_clip_ratio = dual_clip_ratio
        # Training
        self.clip_high = 1 + clip_ratio
        self.clip_low = 1 / self.clip_high
        if self.advantage_normalization:
            self.normalization_ema_tau = normalization_ema_tau
            self.register_buffer('biased_advantage_scale', torch.tensor(0.0))
            self.register_buffer('ema_counter', torch.tensor(0.0))

    def _policy_logits(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # [Batch, Agents, ...]
        B, A = batch['observation', 'obs'].shape[:2]

        global_obs = batch['observation', 'state']
        value_state = batch['value_state']
        obs = batch['observation', 'obs'].flatten(0, 1)
        action_mask = batch['observation', 'avail_actions'].flatten(0, 1)
        policy_state = batch['policy_state'].flatten(0, 1)
        logits, policy_state, value_state = self.model.forward_policy(obs, action_mask, global_obs, policy_state,
                                                                      value_state)

        return logits.reshape(B, A, -1), policy_state.reshape(B, A, -1), value_state

    def _policy_value(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, A = batch['observation', 'obs'].shape[:3]
        obs = batch['observation', 'obs'].transpose(1, 2).flatten(0, 1)
        action_mask = batch['observation', 'avail_actions'].transpose(1, 2).flatten(0, 1)
        policy_state = (
            batch['policy_state']
            .transpose(1, 2)
            .flatten(0, 1)
            [:, :1]
            .transpose(0, 1)
            .contiguous()
        )
        global_obs = batch['observation', 'state']
        value_state = batch['value_state'][:, :1].transpose(0, 1).contiguous()
        logits, value, value_logits, _, _ = self.model(obs, action_mask, global_obs, policy_state, value_state)
        logits = logits.reshape(B, A, T, -1).transpose(1, 2)
        return logits, value, value_logits

    def init_extras(self):
        return {
            'policy_state': torch.zeros((self.n_agents, self.rnn_state_dim), dtype=torch.float32),
            'value_state': torch.zeros(self.rnn_state_dim, dtype=torch.float32),
        }

    def forward_inference(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        logits, policy_state, value_state = self._policy_logits(batch)
        action_dist = Categorical(logits=logits)
        actions = self.sample_actions_from_dist(batch, action_dist)
        log_probs = action_dist.log_prob(actions)
        return {
            'action': actions,
            'log_prob': log_probs,
            'next': {
                'policy_state': policy_state,
                'value_state': value_state,
            }
        }

    @torch.inference_mode()
    def burn_in(self, batch: TensorDict):
        B, T, A = batch['observation', 'obs'].shape[:3]

        obs = batch['observation', 'obs'].transpose(1, 2).flatten(0, 1)
        global_obs = batch['observation', 'state']
        action_mask = batch['observation', 'avail_actions'].transpose(1, 2).flatten(0, 1)
        policy_state = (
            batch['policy_state']
            .transpose(1, 2)
            .flatten(0, 1)
            [:, :1]
            .transpose(0, 1)
            .contiguous()
        )
        value_state = batch['value_state'][:, :1].transpose(0, 1).contiguous()

        _, _, _, policy_state, value_state = self.model(obs, action_mask, global_obs, policy_state, value_state)
        # Policy Mask
        policy_state = policy_state.squeeze(0)
        policy_mask = batch['observation', 'avail_agents'][:, -1:].transpose(1, 2).flatten(0, 1)
        policy_state = torch.where(
            policy_mask,
            policy_state,
            torch.zeros_like(policy_state),
        )
        policy_state = policy_state.reshape(B, A, -1)
        # Value Mask
        # [1, B, 128] -> [B, 1, 128]
        value_state = value_state.squeeze(0)
        # [B, 1]
        value_mask = batch['valid'][:, -1:].squeeze(-1)
        value_state = torch.where(
            value_mask,
            value_state,
            torch.zeros_like(value_state),
        )
        return policy_state, value_state

    def forward_train(self, batch: TensorDict, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.burn_in_length > 0:
            batch_burn_in, batch = batch[:, :self.burn_in_length], batch[:, self.burn_in_length:]
            policy_state, value_state = self.burn_in(batch_burn_in)
            batch['policy_state'][:, 0] = policy_state
            batch['value_state'][:, 0] = value_state
        # Recompute policy and value
        logits, values, value_logits = self._policy_value(batch)
        # Expect batch shape [B, T + 1] for values and obs
        batch = batch[:, :-1]
        curr_values, next_values = values[:, :-1], values[:, 1:].detach()
        value_logits = value_logits[:, :-1]
        actions = batch.get('action')
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        batch_valids = batch.get('valid')
        agent_valids = batch['observation', 'avail_agents']
        # Get log probs
        dist = Categorical(logits=logits[:, :-1])  # exclude bootstrap obs
        entropy = dist.entropy()
        new_log_prob = dist.log_prob(actions)
        old_log_prob = batch.get('log_prob')

        with torch.no_grad():
            advantages = curr_values.detach()
            if self.use_value_transform:
                next_values = value_inv_transform(next_values)
                advantages = value_inv_transform(advantages)
            returns = lambda_returns(
                rewards,
                next_values,
                terminated,
                truncated,
                batch_valids,
                gamma=self.gamma,
                lambda_=self.gae_lambda,
            )
            advantages = returns - advantages
            adv_std, adv_mean = torch.std_mean(torch.masked_select(advantages, batch_valids))

            if self.use_value_transform:
                returns = value_transform(returns)

            if self.advantage_normalization:
                # ACME-style Advantage Normalization
                # https://github.com/google-deepmind/acme/blob/master/acme/agents/jax/ppo/learning.py
                # Use detached advantages for statistics to avoid gradient flow through scale
                batch_advantage_scale = masked_reduce(torch.abs(advantages), batch_valids)
                self.ema_counter = self.ema_counter + 1
                self.biased_advantage_scale = (
                        self.normalization_ema_tau * self.biased_advantage_scale +
                        (1.0 - self.normalization_ema_tau) * batch_advantage_scale
                )
                # Debias
                debias = 1.0 / (1.0 - self.normalization_ema_tau ** self.ema_counter)
                advantage_scale = self.biased_advantage_scale * debias
                # Apply normalization
                advantages = advantages / torch.maximum(advantage_scale,
                                                        torch.tensor(1e-6, device=advantages.device))
                advantages = advantages.clamp(-1.0, 1.0)
                # advantages = (advantages - adv_mean) / (adv_std + 1e-5)
        advantages = advantages.unsqueeze(-1)
        ratio = torch.exp(new_log_prob - old_log_prob).clamp(0.05, 20.0)
        clipped_ratio = torch.clamp(ratio, self.clip_low, self.clip_high)
        surr1 = ratio * advantages
        surr2 = clipped_ratio * advantages
        if self.use_dual_clip:
            clip1 = torch.minimum(surr1, surr2)
            clip2 = torch.maximum(clip1, self.dual_clip_ratio * advantages)
            clipped_objective = torch.where(advantages < 0, clip2, clip1)
        else:
            clipped_objective = torch.minimum(surr1, surr2)

        policy_loss = torch.negative(masked_reduce(clipped_objective, agent_valids))
        value_entropy = self.model.value_loss(value_logits, returns)
        # value_entropy = value_entropy.sum(-1)
        value_loss = masked_reduce(value_entropy, batch_valids)
        entropy_loss = masked_reduce(entropy, agent_valids)
        loss = (policy_loss
                + value_loss
                - self.entropy_coef * entropy_loss)

        with torch.no_grad():
            valid_ratio = agent_valids.float().mean()
            clip_ratio = masked_reduce((clipped_ratio != ratio).float(), agent_valids)
            reward_mean = masked_reduce(rewards, batch_valids)

        return loss, {
            'loss/loss': loss,
            'loss/policy_loss': policy_loss.detach(),
            'loss/value_loss': value_loss.detach(),
            'loss/entropy': entropy_loss.detach(),
            'stats/value_mean': masked_reduce(curr_values.detach(), batch_valids).mean(),
            'stats/adv_mean': adv_mean,
            'stats/adv_std': adv_std,
            'stats/reward_mean': reward_mean,
            'batch/valid_ratio': valid_ratio,
            'batch/clip_ratio': clip_ratio,
        }
