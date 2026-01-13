import torch
from torch import nn
from torch.distributions import Categorical
from tensordict import TensorDict

from brl.agent.agent_base import BRLAgent
from brl.agent.modules.heads import DiscretePolicyHead
from brl.agent.modules.templates import SimbaEncoder
from brl.agent.utils import value_transform, value_inv_transform, masked_mean, masked_reduce, lambda_returns


class RPPOModel(nn.Module):
    """Shared encoder with separate policy and value heads for PPO."""

    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
    ):
        super().__init__()
        self.policy_encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.value_encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )

        self.rnn = nn.Sequential(
            nn.GRUCell(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        self.policy_head = DiscretePolicyHead(hidden_dim, action_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.policy_head(self.policy_encoder(obs))
        value = self.value_head(self.value_encoder(obs)).squeeze(-1)
        return logits, value


class RPPOAgent(BRLAgent):
    """
    PPO Agent for discrete action spaces.
    Expects batch['observation'] (Tensor).
    Returns action, action_log_prob, value.
    """

    def __init__(
            self,
            model: RPPOModel,
            device: torch.device,
            gamma: float = 0.99,
            gae_lambda: float = 0.95,
            clip_ratio: float = 0.2,
            value_coef: float = 0.5,
            entropy_coef: float = 0.01,
            advantage_normalization: bool = True,
            normalization_ema_tau: float = 0.995,
            use_dual_clip: bool = False,
            dual_clip_ratio: float = 3.0,
            use_value_transform: bool = True,
    ):
        super().__init__(model, device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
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

    def _policy_value(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        obs = batch['observation']
        logits, value = self.model(obs)
        return logits, value

    def forward_inference(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        logits, value = self._policy_value(batch)
        action_dist = Categorical(logits=logits)
        actions = self.sample_actions_from_dist(batch, action_dist)
        log_probs = action_dist.log_prob(actions)
        return {
            'action': actions,
            'log_prob': log_probs,
        }

    def forward_train(self, batch: TensorDict, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Recompute policy and value
        obs = batch.get('observation')
        logits, values = self.model(obs)
        # Expect batch shape [B, T + 1] for values and obs
        batch = batch[:, :-1]
        curr_values, next_values = values[:, :-1], values[:, 1:].detach()
        actions = batch.get('action')
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        valids = batch.get('valid')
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
                valids,
                gamma=self.gamma,
                lambda_=self.gae_lambda,
            )
            advantages = returns - advantages
            if self.use_value_transform:
                returns = value_transform(returns)

            if self.advantage_normalization:
                # ACME-style Advantage Normalization
                # https://github.com/google-deepmind/acme/blob/master/acme/agents/jax/ppo/learning.py
                # Use detached advantages for statistics to avoid gradient flow through scale
                batch_advantage_scale = masked_mean(torch.abs(advantages), valids)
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

        policy_loss = torch.negative(
            masked_reduce(clipped_objective, valids)
        )
        value_loss = masked_reduce((returns - curr_values) ** 2, valids)
        entropy_loss = masked_reduce(entropy, valids)
        loss = (policy_loss
                + self.value_coef * value_loss
                - self.entropy_coef * entropy_loss)

        with torch.no_grad():
            valid_ratio = valids.float().mean()
            clip_ratio = masked_reduce((clipped_ratio != ratio).float(), valids)

        return loss, {
            'loss': loss,
            'policy_loss': policy_loss.detach(),
            'value_loss': value_loss.detach(),
            'entropy': entropy_loss.detach(),
            'value_mean': curr_values.detach().mean(),
            'adv_mean': entropy_loss.detach(),
            'valid_ratio': valid_ratio,
            'clip_ratio': clip_ratio,
        }
