import torch
from tensordict import TensorDict
from torch import nn, Tensor
from torch.distributions import Categorical

from .agent_base import BRLAgent
from .model.templates import SimbaEncoder
from .model.heads import QHead


class DQNModel(nn.Module):
    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            block_num: int = 2,
            dueling: bool = True,
    ):
        super().__init__()
        self.encoder = SimbaEncoder(
            input_dim, hidden_dim, block_num, tail_layer_norm=True
        )
        self.head = QHead(hidden_dim, action_dim, dueling)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.encoder(x)
        q_values = self.head(logits)
        return q_values


class DQNAgent(BRLAgent):
    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
            gamma: float = 0.997,
            lambda_: float = 0.8,
            use_target_network: bool = False,
            use_value_transform: bool = True,
            target_epsilon: float = 0.01,
            explore_type: str = 'epsilon_greedy',
            epsilon: float = 0.9,
            epsilon_min: float = 0.01,
            epsilon_decay: float = 0.995,
    ):
        super().__init__(model, device)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.use_target_network = use_target_network
        self.use_value_transform = use_value_transform
        self.target_epsilon = target_epsilon

        self.explore_type = explore_type
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_q_values(self, batch: TensorDict) -> torch.Tensor:
        observation = batch['observation']
        q_values = self.model(observation)
        return q_values

    def get_loss_module(self) -> 'DQNLoss':
        from .learner.operators import DQNLoss
        return DQNLoss(
            self,
            self.gamma,
            self.lambda_,
            self.use_target_network,
            self.use_value_transform,
            self.target_epsilon,
        )

    @staticmethod
    def sample_action_from_q(q_values: torch.Tensor, epsilons: torch.Tensor | float) -> tuple[Tensor, Tensor]:
        """Epsilon Greedy"""
        num_actions = q_values.shape[-1]
        greedy_actions = torch.argmax(q_values, dim=-1, keepdim=True)
        # Produce random actions
        action_probs = epsilons / torch.full_like(q_values, num_actions, device=q_values.device)
        action_probs.scatter_(-1, greedy_actions, 1 - epsilons + epsilons / num_actions)
        action_dist = Categorical(probs=action_probs)
        actions = action_dist.sample()
        return actions, action_probs

    def forward_exploit(self, batch: TensorDict, **kwargs):
        q_values = self.get_q_values(batch)
        greedy_actions = torch.argmax(q_values, dim=-1, keepdim=True)
        return {
            'action': greedy_actions,
        }

    def forward_explore(self, batch: TensorDict, **kwargs):
        epsilons = 0.05
        q_values = self.get_q_values(batch)
        actions, action_probs = self.sample_action_from_q(q_values, epsilons)
        return {
            'action': actions,
        }

    def _get_epsilons(self, n: int, eps: float = 0.4, alpha: float = 7.0):
        eps = torch.tensor(eps, device=self.device)
        ids = torch.arange(0, n, device=self.device)
        epsilons = eps ** (1 + ids / (n - 1) * alpha)
        return epsilons
