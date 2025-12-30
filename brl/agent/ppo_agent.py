import torch
from torch.distributions import Categorical
from tensordict import TensorDict

from .agent_base import BRLAgent
from .model.ppo_model import PPOModel


class PPOAgent(BRLAgent):
    """
    PPO Agent for discrete action spaces.
    Expects batch['observation'] (Tensor).
    Returns action, action_log_prob, value.
    """

    def __init__(
            self,
            model: PPOModel,
            device: torch.device,
            gamma: float = 0.997,
            gae_lambda: float = 0.95,
            clip_ratio: float = 0.2,
            value_coef: float = 0.5,
            entropy_coef: float = 0.01,
            advantage_normalization: bool = True,
            normalization_ema_tau: float = 0.995,
    ):
        super().__init__(model, device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.advantage_normalization = advantage_normalization
        self.normalization_ema_tau = normalization_ema_tau

    def get_loss_module(self) -> 'PPOLoss':
        from .learner.operators import PPOLoss
        return PPOLoss(
            self,
            self.clip_ratio,
            self.value_coef,
            self.entropy_coef,
            self.gamma,
            self.gae_lambda,
            self.advantage_normalization,
            self.normalization_ema_tau,
        )

    def _policy_value(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        obs = batch['observation']
        logits, value = self.model(obs)
        return logits, value

    def forward_exploit(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        logits, value = self._policy_value(batch)
        action = torch.argmax(logits, dim=-1)
        action_probs = Categorical(logits=logits).log_prob(action)
        return {
            'action': action,
            'action_probs': action_probs,
        }

    def forward_explore(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        logits, value = self._policy_value(batch)
        dist = Categorical(logits=logits)
        action = dist.sample()
        action_probs = dist.log_prob(action)
        return {
            'action': action,
            'action_probs': action_probs,
        }


