import torch
from torch import nn


class PQNAgent:
    def __init__(
            self,
            model: nn.Module,
    ):
        self.model = model

    def __call__(self, obs):
        q_values, q_probs = self.model(obs['obs'])
        pass

    def _get_epsilons(self, n: int, eps: float = 0.4, alpha: float = 7.0):
        eps = torch.tensor(eps)
        ids = torch.arange(0, n)
        epsilons = eps ** (1 + ids / (n - 1) * alpha)
        return epsilons
