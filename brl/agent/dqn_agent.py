import torch
from tensordict import TensorDict
from torch import nn, Tensor
from torch.distributions import Categorical

from .agent_base import BRLAgent
from .model.heads import QHead
from .model.templates import SimbaEncoder
from .utils import value_transform, value_inv_transform, q_at_actions, masked_reduce, lambda_returns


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
            worker_num: int,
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

        self.worker_num = worker_num

        self.explore_type = explore_type
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_q_values(self, batch: TensorDict) -> torch.Tensor:
        observation = batch['observation']
        q_values = self.model(observation)
        return q_values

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
        epsilons = self._get_epsilons(batch)
        q_values = self.get_q_values(batch)
        actions, action_probs = self.sample_action_from_q(q_values, epsilons)
        return {
            'action': actions,
        }

    def evaluate_obs(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        # Evaluate q values
        q_values = self.get_q_values(batch)
        curr_q_values, next_q_values = q_values[:, :-1], q_values[:, 1:].detach()
        # Get actions
        online_actions = batch.get('action')[:, :-1]
        target_actions, _ = self.sample_action_from_q(next_q_values, self.target_epsilon)
        # Gather q values via actions
        online_q = q_at_actions(curr_q_values, online_actions)
        target_q = q_at_actions(next_q_values, target_actions)
        return online_q, target_q

    def forward_train(self, batch: TensorDict, **kwargs):
        curr_q_values, next_q_values = self.evaluate_obs(batch)
        # Last step is only for terminal state
        batch = batch[:, :-1]
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        valids = batch.get('valid')

        with torch.no_grad():
            if self.use_value_transform:
                next_q_values = value_inv_transform(next_q_values)
            target_q = lambda_returns(
                rewards,
                next_q_values,
                terminated,
                truncated,
                valids,
                gamma=self.gamma,
                lambda_=self.lambda_,
            ).detach()
            if self.use_value_transform:
                target_q = value_transform(target_q)

        td_error = curr_q_values - target_q
        q_loss = masked_reduce(torch.square(td_error), valids)
        with torch.no_grad():
            if self.use_value_transform:
                curr_q_values = value_inv_transform(curr_q_values)
            mean_q = masked_reduce(curr_q_values, valids)
            td_error_abs = masked_reduce(torch.abs(td_error), valids)
            valid_ratio = valids.float().mean()
        return q_loss, {
            'loss': q_loss,
            'mean_q': mean_q,
            'td_error': td_error_abs,
            'valid_ratio': valid_ratio,
        }

    def _get_epsilons(self, batch: TensorDict, eps: float = 0.4, alpha: float = 7.0):
        worker_ids = batch.get('worker_id')
        eps = torch.tensor(eps, device=self.device)
        epsilons = eps ** (1 + worker_ids / (self.worker_num - 1) * alpha)
        return epsilons.unsqueeze(-1)
