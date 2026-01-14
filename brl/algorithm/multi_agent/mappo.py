import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical

from ...agent.agent_base import BRLAgent
from ...agent.modules.heads import DiscretePolicyHead, HLGaussValueHead
from ...agent.modules.templates import SimbaEncoder
from ...agent.utils import value_transform, value_inv_transform, masked_mean, masked_reduce, lambda_returns


class MAPPOModel(nn.Module):
    """Shared encoder with separate policy and value heads for PPO."""

    def __init__(
            self,
            input_dim: int,
            state_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
    ):
        super().__init__()
        self.policy_encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.value_encoder = SimbaEncoder(
            state_dim, hidden_dim, block_num, tail_layer_norm=True
        )

        self.policy_rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.policy_rnn_norm = nn.LayerNorm(hidden_dim)
        # TODO: Try stateless value net (Value already based on global info)
        # self.value_rnn = nn.GRUCell(hidden_dim, hidden_dim)

        self.policy_head = DiscretePolicyHead(hidden_dim, action_dim)
        self.value_head = HLGaussValueHead(
            hidden_dim, 51, -50, 50
        )

    def forward_policy(
            self,
            obs: torch.Tensor,
            avail_actions: torch.Tensor,
            rnn_state: torch.Tensor,
    ) -> torch.Tensor:
        embeds = self.policy_encoder(obs)
        embeds, rnn_state = self.policy_rnn(embeds, rnn_state)
        logits = self.policy_head(embeds)
        logits -= (1.0 - avail_actions.float()) * 1e8
        return logits

    def forward(
            self,
            obs: torch.Tensor,
            avail_actions: torch.Tensor,
            global_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.policy_head(self.policy_encoder(obs))
        logits -= (1.0 - avail_actions.float()) * 1e8
        value, value_logits = self.value_head(self.value_encoder(global_state))
        return logits, value, value_logits

    def value_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target_probs = self.value_head.transform_to_probs(target)
        value_loss = F.cross_entropy(logits.transpose(-1, -2), target_probs.transpose(-1, -2), reduction='none')
        return value_loss


class MAPPOAgent(BRLAgent):
    model: MAPPOModel

    def __init__(
            self,
            input_dim: int,
            state_dim: int,
            action_dim: int,
            device: torch.device,
            gamma: float = 0.99,
            gae_lambda: float = 0.95,
            clip_ratio: float = 0.2,
            entropy_coef: float = 0.01,
            advantage_normalization: bool = True,
            normalization_ema_tau: float = 0.995,
            use_dual_clip: bool = False,
            dual_clip_ratio: float = 3.0,
            use_value_transform: bool = False,
    ):
        model = MAPPOModel(
            input_dim,
            state_dim,
            action_dim,
        )
        super().__init__(model, device)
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

    def _policy_logits(self, batch: TensorDict) -> torch.Tensor:
        obs = batch['observation', 'obs']
        action_mask = batch['observation', 'avail_actions']
        logits = self.model.forward_policy(obs, action_mask)
        return logits

    def _policy_value(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = batch['observation', 'obs']
        state = batch['observation', 'state']
        action_mask = batch['observation', 'avail_actions']
        logits, value, value_logits = self.model(obs, action_mask, state)
        return logits, value, value_logits

    def forward_inference(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        logits = self._policy_logits(batch)
        action_dist = Categorical(logits=logits)
        actions = self.sample_actions_from_dist(batch, action_dist)
        log_probs = action_dist.log_prob(actions)
        return {
            'action': actions,
            'log_prob': log_probs,
        }

    def forward_train(self, batch: TensorDict, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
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
                batch_advantage_scale = masked_mean(torch.abs(advantages), batch_valids)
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
            'stats/entropy': entropy_loss.detach(),
            'stats/value_mean': masked_reduce(curr_values.detach(), batch_valids).mean(),
            'stats/adv_mean': adv_mean,
            'stats/adv_std': adv_std,
            'stats/reward_mean': reward_mean,
            'batch/valid_ratio': valid_ratio,
            'batch/clip_ratio': clip_ratio,
        }
