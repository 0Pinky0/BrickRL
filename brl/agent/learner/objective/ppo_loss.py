import torch
from tensordict import TensorDict
from torch.distributions import Categorical

from ..objective_base import LossModule
from brl.agent.ppo_agent import PPOAgent
from ..utils.tensor_utils import masked_mean, masked_reduce


def compute_gae(
        rewards: torch.Tensor,
        values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        valids: torch.Tensor,
        gamma: float,
        gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    rewards, values: shape [B, T]
    values should include bootstrap value for last step (shape [B, T+1])
    terminated/truncated/valids: [B, T]
    """
    terminated = terminated.float()
    truncated = truncated.float()
    valids = valids.float()
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_adv = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(T)):
        mask = (1.0 - terminated[:, t]) * (1.0 - truncated[:, t]) * valids[:, t]
        delta = rewards[:, t] + gamma * values[:, t + 1] * mask - values[:, t]
        last_adv = delta + gamma * gae_lambda * mask * last_adv
        advantages[:, t] = last_adv
    returns = advantages + values[:, :-1]
    return advantages, returns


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
    ):
        super().__init__(agent)
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        # Recompute policy and value
        obs = batch.get('observation')
        logits, values = self.agent.model(obs)
        # Expect batch shape [B, T+1] for values and obs
        batch = batch[:, :-1]
        # old_action_probs = batch.get('action_probs')
        # old_log_prob = torch.log(old_action_probs)
        old_log_prob = batch.get('action_probs')
        actions = batch.get('action')
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        valids = batch.get('valid')
        # values shape [B, T+1] if obs has that shape
        dist = Categorical(logits=logits[:, :-1])  # exclude bootstrap obs
        new_log_prob = dist.log_prob(actions)
        entropy = dist.entropy()

        advantages, returns = compute_gae(
            rewards,  # last reward unused
            values,
            terminated,
            truncated,
            valids,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        ratio = torch.exp(new_log_prob - old_log_prob)
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
        policy_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages)

        value_pred = values[:, :-1]
        value_loss = (returns - value_pred) ** 2

        loss = masked_reduce(policy_loss, valids) \
               + self.value_coef * masked_reduce(value_loss, valids) \
               - self.entropy_coef * masked_reduce(entropy, valids)

        with torch.no_grad():
            valid_ratio = valids.float().mean()
            clip_ratio = masked_reduce((clipped_ratio != ratio).float(), valids)
        return {
            'loss': loss,
            'policy_loss': masked_reduce(policy_loss, valids),
            'value_loss': masked_reduce(value_loss, valids),
            'entropy': masked_reduce(entropy, valids),
            'valid_ratio': valid_ratio,
            'clip_ratio': clip_ratio,
        }
