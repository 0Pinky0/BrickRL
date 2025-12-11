import torch
from torch import nn

from .agent_base import AgentBase


class DistributionalDQNAgent(AgentBase):
    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
    ):
        super().__init__(model, device)

    def __call__(self, obs, greedy=False):
        q_values, q_probs = self.model(obs['obs'])
        avail_actions = obs['avail_actions'].to(self.device)
        actions = torch.argmax(q_values - avail_actions * 1e8, dim=-1)
        if not greedy:
            # Produce random actions
            leading_size, action_size = avail_actions.shape[:-1], avail_actions.shape[-1]
            action_probs = avail_actions.float().view(-1, action_size)
            action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True)
            random_actions = torch.multinomial(action_probs, num_samples=1).reshape(*leading_size)
            # Select by epsilons
            epsilons = self._get_epsilons(leading_size[0]).unsqueeze(-1).expand_as(random_actions)
            random_probs = torch.rand(leading_size, device=self.device)
            actions = torch.where(
                random_probs < epsilons,
                random_actions,
                actions
            )
        return actions

    def _get_epsilons(self, n: int, eps: float = 0.4, alpha: float = 7.0):
        eps = torch.tensor(eps, device=self.device)
        ids = torch.arange(0, n, device=self.device)
        epsilons = eps ** (1 + ids / (n - 1) * alpha)
        return epsilons
