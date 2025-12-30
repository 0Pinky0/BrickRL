import torch
from tensordict import TensorDict
from torch.distributions import Categorical

from .objective_base import LossModule
from ...utils import value_transform, value_inv_transform, masked_mean, masked_reduce, lambda_returns
from ... import PPOAgent


class PPOLoss(LossModule):
    agent: PPOAgent

    def __init__(
            self,
            agent: PPOAgent,
            clip_ratio: float = 0.2,
            value_coef: float = 0.5,
            entropy_coef: float = 0.01,
            gamma: float = 0.99,
            gae_lambda: float = 0.95,
            advantage_normalization: bool = True,
            normalization_ema_tau: float = 0.995,
            use_dual_clip: bool = False,
            dual_clip_ratio: float = 3.0,
            use_value_transform: bool = True,
    ):
        super().__init__(agent)
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.advantage_normalization = advantage_normalization
        self.use_value_transform = use_value_transform
        self.use_dual_clip = use_dual_clip
        self.dual_clip_ratio = dual_clip_ratio

        self.clip_high = 1 + clip_ratio
        self.clip_low = 1 / clip_ratio
        if self.advantage_normalization:
            self.normalization_ema_tau = normalization_ema_tau
            self.register_buffer('biased_advantage_scale', torch.tensor(0.0))
            self.register_buffer('ema_counter', torch.tensor(0.0))

    def forward(self, batch: TensorDict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Recompute policy and value
        obs = batch.get('observation')
        logits, values = self.agent.model(obs)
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
        old_log_prob = batch.get('action_probs')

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
                gae_lambda=self.gae_lambda,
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
                advantages = advantages / torch.maximum(advantage_scale, torch.tensor(1e-6, device=advantages.device))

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
            'valid_ratio': valid_ratio,
            'clip_ratio': clip_ratio,
        }
