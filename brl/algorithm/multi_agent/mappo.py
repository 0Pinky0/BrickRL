import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical

from .modules.smac import SMACEncoder, SMACPolicyHead
from ...agent.agent_base import BRLAgent
from ...agent.modules.heads import DiscretePolicyHead, HLGaussValueHead
from ...agent.utils import masked_reduce, vtrace_returns


class MAPPOModel(nn.Module):
    """Shared encoder with separate policy and value heads for PPO."""

    def __init__(
            self,
            num_agents: int,
            num_actions: int,
            num_ally: int,
            num_enemy: int,
            obs_dim_own: int,
            obs_dim_ally: int,
            obs_dim_enemy: int,
            state_dim_own: int,
            state_dim_ally: int,
            state_dim_enemy: int,
            hidden_dim: int = 128,
            key_size: int = 32,
    ):
        super().__init__()
        # Encoders
        self.policy_encoder = SMACEncoder(num_ally, num_enemy, obs_dim_own, obs_dim_ally, obs_dim_enemy, hidden_dim)
        self.value_encoder = SMACEncoder(num_ally, num_enemy, state_dim_own, state_dim_ally, state_dim_enemy,
                                         hidden_dim)
        # Torso
        self.policy_rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.value_rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.policy_rnn_norm = nn.LayerNorm(hidden_dim)
        self.value_rnn_norm = nn.LayerNorm(hidden_dim)
        # Heads
        self.policy_head = SMACPolicyHead(hidden_dim, hidden_dim // 2, key_size)
        self.value_head = HLGaussValueHead(hidden_dim, 51, -50, 50)

    def forward(
            self,
            obs_own: torch.Tensor,
            obs_allies: torch.Tensor,
            obs_enemies: torch.Tensor,
            obs_ally_mask: torch.Tensor,
            obs_enemy_mask: torch.Tensor,
            state_own: torch.Tensor,
            state_allies: torch.Tensor,
            state_enemies: torch.Tensor,
            state_ally_mask: torch.Tensor,
            state_enemy_mask: torch.Tensor,
            policy_state: torch.Tensor,
            value_state: torch.Tensor,
            medivac_mask: torch.Tensor,
            avail_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Policy Core
        policy_embeds, target_embeds = self.policy_encoder(
            obs_own, obs_allies, obs_enemies, obs_ally_mask, obs_enemy_mask, medivac_mask,
        )
        policy_embeds, policy_state = self.policy_rnn(policy_embeds.unsqueeze(1), policy_state.unsqueeze(0))
        policy_embeds, policy_state = policy_embeds.squeeze(1), policy_state.squeeze(0)
        policy_embeds = self.policy_rnn_norm(policy_embeds)
        # Policy Head
        policy_logits = self.policy_head(policy_embeds, target_embeds)
        policy_logits -= (1.0 - avail_actions.float()) * 1e8
        # Value Core
        value_embeds, _ = self.value_encoder(
            state_own, state_allies, state_enemies, state_ally_mask, state_enemy_mask, medivac_mask,
        )
        value_embeds, value_state = self.value_rnn(value_embeds.unsqueeze(1), value_state.unsqueeze(0))
        value_embeds, value_state = value_embeds.squeeze(1), value_state.squeeze(0)
        # Return
        return policy_logits, policy_state, value_state

    def forward_unroll(
            self,
            obs_own: torch.Tensor,
            obs_allies: torch.Tensor,
            obs_enemies: torch.Tensor,
            obs_ally_mask: torch.Tensor,
            obs_enemy_mask: torch.Tensor,
            state_own: torch.Tensor,
            state_allies: torch.Tensor,
            state_enemies: torch.Tensor,
            state_ally_mask: torch.Tensor,
            state_enemy_mask: torch.Tensor,
            policy_state: torch.Tensor,
            value_state: torch.Tensor,
            medivac_mask: torch.Tensor,
            avail_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Policy Core
        policy_embeds, target_embeds = self.policy_encoder(
            obs_own, obs_allies, obs_enemies, obs_ally_mask, obs_enemy_mask, medivac_mask
        )
        policy_embeds, policy_state = self.policy_rnn(policy_embeds, policy_state)
        policy_embeds = self.policy_rnn_norm(policy_embeds)
        # Policy Head
        logits = self.policy_head(policy_embeds, target_embeds)
        logits -= (1.0 - avail_actions.float()) * 1e8
        # Value Core
        value_embeds, _ = self.value_encoder(
            state_own, state_allies, state_enemies, state_ally_mask, state_enemy_mask, medivac_mask
        )
        value_embeds, value_state = self.value_rnn(value_embeds, value_state)
        value_embeds = self.value_rnn_norm(value_embeds)
        # Value Head
        value, value_logits = self.value_head(value_embeds)
        # Return
        return logits, value, value_logits, policy_state, value_state

    def value_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_probs = self.value_head.transform_to_probs(target)
        value_loss = F.cross_entropy(logits.transpose(-1, -2), target_probs.transpose(-1, -2), reduction='none')
        return value_loss


class MAPPOAgent(BRLAgent):
    model: MAPPOModel

    def __init__(
            self,
            dim_args: dict[str, int],
            burn_in_length: int,
            gamma: float = 0.99,
            gae_lambda: float = 0.95,
            clip_ratio: float = 0.2,
            entropy_coef: float = 0.01,
            advantage_normalization: bool = True,
            normalization_ema_tau: float = 0.995,
            use_dual_clip: bool = True,
            dual_clip_ratio: float = 3.0,
            hidden_dim: int = 128,
            target_tau: float = 0.889,
    ):
        model = MAPPOModel(
            **dim_args,
            hidden_dim=hidden_dim,
        )
        self.n_agents = dim_args['num_agents']
        self.rnn_state_dim = hidden_dim
        self.burn_in_length = burn_in_length
        super().__init__(model, use_target_model=True, target_model_tau=target_tau)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.entropy_coef = entropy_coef
        self.advantage_normalization = advantage_normalization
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

    def init_target_model(self):
        super().init_target_model()
        if self.target_model is not None:
            self.target_model.policy_rnn.flatten_parameters()
            self.target_model.value_rnn.flatten_parameters()

    def _policy_logits(
            self, batch: TensorDict, use_target_model: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model: MAPPOModel = self.get_model(use_target_model)
        # [Batch, Agents, ...]
        B, A = batch['observation', 'obs', 'agent_mask'].shape[:2]
        # Flatten
        value_state = batch['value_state'].flatten(0, 1)
        policy_state = batch['policy_state'].flatten(0, 1)
        # Obs
        obs: TensorDict = batch['observation', 'obs'].flatten(0, 1)
        obs_own = torch.concat([obs['own'], obs['move']], dim=-1)
        obs_allies = obs['ally']
        obs_enemies = obs['enemy']
        obs_ally_mask = obs['ally_mask']
        obs_enemy_mask = obs['enemy_mask']
        medivac_mask = obs['medivac_mask']
        # State
        global_obs: TensorDict = batch['observation', 'state'].flatten(0, 1)
        state_own = torch.concat([global_obs['own'], global_obs['last_action'][:, 0]], dim=-1)
        state_allies = torch.concat([global_obs['allies'], global_obs['last_action'][:, 1:]], dim=-1)
        state_enemies = global_obs['enemies']
        state_ally_mask = global_obs['ally_mask']
        state_enemy_mask = global_obs['enemy_mask']
        # Action
        action_mask = batch['observation', 'avail_actions'].flatten(0, 1)
        # Infer
        logits, policy_state, value_state = model(
            obs_own,
            obs_allies,
            obs_enemies,
            obs_ally_mask,
            obs_enemy_mask,
            state_own,
            state_allies,
            state_enemies,
            state_ally_mask,
            state_enemy_mask,
            policy_state,
            value_state,
            medivac_mask,
            action_mask,
        )
        return logits.reshape(B, A, -1), policy_state.reshape(B, A, -1), value_state.reshape(B, A, -1)

    def _policy_value(
            self, batch: TensorDict, use_target_model: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model: MAPPOModel = self.get_model(use_target_model)
        # [Batch, T, ...]
        B, T = batch['observation', 'obs', 'agent_mask'].shape[:2]
        # Flatten
        value_state = batch['value_state'][:, :1].transpose(0, 1).contiguous()
        policy_state = batch['policy_state'][:, :1].transpose(0, 1).contiguous()
        # Obs
        obs = batch['observation', 'obs']
        obs_own = torch.concat([obs['own'], obs['move']], dim=-1)
        obs_allies = obs['ally']
        obs_enemies = obs['enemy']
        obs_ally_mask = obs['ally_mask']
        obs_enemy_mask = obs['enemy_mask']
        medivac_mask = obs['medivac_mask']
        # State
        global_obs = batch['observation', 'state']
        state_own = torch.concat([global_obs['own'], global_obs['last_action'][:, :, 0]], dim=-1)
        state_allies = torch.concat([global_obs['allies'], global_obs['last_action'][:, :, 1:]], dim=-1)
        state_enemies = global_obs['enemies']
        state_ally_mask = global_obs['ally_mask']
        state_enemy_mask = global_obs['enemy_mask']
        # Action
        action_mask = batch['observation', 'avail_actions']
        # Infer
        logits, value, value_logits, _, _ = model.forward_unroll(
            obs_own,
            obs_allies,
            obs_enemies,
            obs_ally_mask,
            obs_enemy_mask,
            state_own,
            state_allies,
            state_enemies,
            state_ally_mask,
            state_enemy_mask,
            policy_state,
            value_state,
            medivac_mask,
            action_mask,
        )
        return logits, value, value_logits

    def init_extras(self):
        return {
            'policy_state': torch.zeros((self.n_agents, self.rnn_state_dim), dtype=torch.float32),
            'value_state': torch.zeros((self.n_agents, self.rnn_state_dim), dtype=torch.float32),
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
    def burn_in(self, batch: TensorDict, use_target_model: bool = False):
        model = self.get_model(use_target_model)
        # [Batch, T, ...]
        B, T = batch['observation', 'obs', 'agent_mask'].shape[:2]
        # Flatten
        value_state = batch['value_state'][:, :1].transpose(0, 1).contiguous()
        policy_state = batch['policy_state'][:, :1].transpose(0, 1).contiguous()
        # Obs
        obs = batch['observation', 'obs']
        obs_own = torch.concat([obs['own'], obs['move']], dim=-1)
        obs_allies = obs['ally']
        obs_enemies = obs['enemy']
        obs_ally_mask = obs['ally_mask']
        obs_enemy_mask = obs['enemy_mask']
        medivac_mask = obs['medivac_mask']
        # State
        global_obs = batch['observation', 'state']
        state_own = torch.concat([global_obs['own'], global_obs['last_action'][:, :, 0]], dim=-1)
        state_allies = torch.concat([global_obs['allies'], global_obs['last_action'][:, :, 1:]], dim=-1)
        state_enemies = global_obs['enemies']
        state_ally_mask = global_obs['ally_mask']
        state_enemy_mask = global_obs['enemy_mask']
        # Action
        action_mask = batch['observation', 'avail_actions']
        # Infer
        _, _, _, policy_state, value_state = model.forward_unroll(
            obs_own,
            obs_allies,
            obs_enemies,
            obs_ally_mask,
            obs_enemy_mask,
            state_own,
            state_allies,
            state_enemies,
            state_ally_mask,
            state_enemy_mask,
            policy_state,
            value_state,
            medivac_mask,
            action_mask,
        )
        # Policy Mask
        policy_state = policy_state.squeeze(0)
        policy_mask = batch['valid'][:, -1:]
        policy_state = torch.where(
            policy_mask,
            policy_state,
            torch.zeros_like(policy_state),
        )
        # Value Mask
        value_state = value_state.squeeze(0)
        value_mask = batch['valid'][:, -1:]
        value_state = torch.where(
            value_mask,
            value_state,
            torch.zeros_like(value_state),
        )
        return policy_state, value_state

    def flatten_agent_dim(self, batch: TensorDict) -> TensorDict:
        B, T, A = batch['observation', 'obs', 'agent_mask'].shape[:3]

        def _flatten_agent_dim(tensor: torch.Tensor) -> torch.Tensor:
            if not torch.is_tensor(tensor):
                return tensor
            if tensor.shape[:2] != (B, T):
                return tensor
            if tensor.dim() >= 3 and tensor.shape[2] == A:
                # [B, T, A, ...] -> [B, A, T, ...] -> [B*A, T, ...]
                return tensor.transpose(1, 2).flatten(0, 1)
            # [B, T, ...] -> [B, T, A, ...] -> [B, A, T, ...] -> [B*A, T, ...]
            expanded = tensor.unsqueeze(2).expand(B, T, A, *tensor.shape[2:])
            return expanded.transpose(1, 2).flatten(0, 1)

        return batch.apply(_flatten_agent_dim, batch_size=[B * A, T])

    def forward_train(self, batch: TensorDict, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch = self.flatten_agent_dim(batch)
        if self.burn_in_length > 0:
            batch_burn_in, batch = batch[:, :self.burn_in_length], batch[:, self.burn_in_length:]
        # Target Policy
        with torch.no_grad():
            if self.burn_in_length > 0:
                (
                    batch['policy_state'][:, 0],
                    batch['value_state'][:, 0],
                ) = self.burn_in(batch_burn_in, use_target_model=True)
            old_logits, _, _ = self._policy_value(batch, use_target_model=True)
            if self.burn_in_length > 0:
                (
                    batch['policy_state'][:, 0],
                    batch['value_state'][:, 0],
                ) = self.burn_in(batch_burn_in)
        new_logits, values, value_logits = self._policy_value(batch)
        # Expect batch shape [B, T + 1] for values and obs
        batch = batch[:, :-1]
        curr_values, next_values = values[:, :-1], values[:, 1:].detach()
        value_logits = value_logits[:, :-1]
        actions = batch.get('action')
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        # Valids
        batch_valids = batch.get('valid')
        agent_valids = batch['observation', 'obs', 'agent_mask'].bool()
        # Get log probs
        ref_dist = Categorical(logits=old_logits[:, :-1])
        new_dist = Categorical(logits=new_logits[:, :-1])
        refer_log_prob = ref_dist.log_prob(actions)
        target_log_prob = new_dist.log_prob(actions)
        behav_log_prob = batch.get('log_prob')

        rhos = torch.exp(behav_log_prob - refer_log_prob)
        is_ratio = torch.clip(rhos, 0.0, 2.0)
        logp_ratio = is_ratio * torch.exp(target_log_prob - behav_log_prob)

        entropy = new_dist.entropy()

        with torch.no_grad():
            returns, advantages = vtrace_returns(
                rewards,
                curr_values.detach(),
                next_values,
                rhos,
                terminated,
                truncated,
                batch_valids,
                gamma=self.gamma,
                lambda_=self.gae_lambda,
            )
            adv_std, adv_mean = torch.std_mean(torch.masked_select(advantages, batch_valids))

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

        clipped_ratio = torch.clamp(logp_ratio, self.clip_low, self.clip_high)
        surr1 = logp_ratio * advantages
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
            clip_ratio = masked_reduce((clipped_ratio != logp_ratio).float(), agent_valids)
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
