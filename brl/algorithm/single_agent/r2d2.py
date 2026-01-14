import torch
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical

from brl.agent.agent_base import BRLAgent
from brl.agent.modules.heads import QHead
from brl.agent.modules.templates import SimbaEncoder
from brl.agent.utils import value_transform, value_inv_transform, q_at_actions, masked_reduce, lambda_returns


class R2D2Model(nn.Module):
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
        self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.rnn_norm = nn.LayerNorm(hidden_dim)
        self.head = QHead(hidden_dim, action_dim, dueling)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        origin_ndim = h.ndim
        if origin_ndim == 2:
            x, h = x.unsqueeze(1), h.unsqueeze(0)

        embeds = self.encoder(x)
        embeds, h = self.rnn(embeds, h)
        q_values = self.head(self.rnn_norm(embeds))

        if origin_ndim == 2:
            q_values, h = q_values.squeeze(1), h.squeeze(0)
        return q_values, h


class R2D2Agent(BRLAgent):
    def __init__(
            self,
            input_dim: int,
            action_dim: int,
            burn_in_length: int,
            worker_num: int,
            hidden_dim: int = 128,
            block_num: int = 2,
            dueling: bool = True,
            gamma: float = 0.99,
            lambda_: float = 0.8,
            use_target_network: bool = False,
            use_value_transform: bool = True,
            target_epsilon: float = 0.01,
            explore_type: str = 'epsilon_greedy',
            epsilon: float = 0.9,
            epsilon_min: float = 0.01,
            epsilon_decay: float = 0.995,
    ):
        model = R2D2Model(input_dim,
                          action_dim,
                          hidden_dim,
                          block_num,
                          dueling)
        self.rnn_state_dim = hidden_dim
        super().__init__(model)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.use_target_network = use_target_network
        self.use_value_transform = use_value_transform
        self.target_epsilon = target_epsilon
        self.burn_in_length = burn_in_length

        self.worker_num = worker_num

        self.explore_type = explore_type
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

    def get_epsilons(self, batch: TensorDict, eps: float = 0.4, alpha: float = 7.0):
        worker_ids = batch.get('worker_id')
        eps = torch.tensor(eps, device=self.device)
        epsilons = eps ** (1 + worker_ids / (self.worker_num - 1) * alpha)
        epsilons = torch.where(worker_ids < 0, 0.0, epsilons)
        return epsilons.unsqueeze(-1)

    def get_q_values(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        observation = batch['observation']
        rnn_state = batch['rnn_state']
        if rnn_state.ndim == 3:
            rnn_state = rnn_state[:, :1].transpose(0, 1).contiguous()
        q_values, new_state = self.model(observation, rnn_state)
        return q_values, new_state

    def get_selected_values(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        # Evaluate q values
        q_values, new_state = self.get_q_values(batch)
        curr_q_values, next_q_values = q_values[:, :-1], q_values[:, 1:].detach()
        # Get actions
        online_actions = batch.get('action')[:, :-1]
        target_action_dist = self.get_dist_from_q_values(next_q_values, self.target_epsilon)
        target_actions = target_action_dist.sample()
        # Gather q values via actions
        online_q = q_at_actions(curr_q_values, online_actions)
        target_q = q_at_actions(next_q_values, target_actions)
        return online_q, target_q

    @staticmethod
    def get_dist_from_q_values(q_values: torch.Tensor,
                               epsilons: torch.Tensor | float) -> torch.distributions.Distribution:
        """Epsilon Greedy"""
        num_actions = q_values.shape[-1]
        greedy_actions = torch.argmax(q_values, dim=-1, keepdim=True)
        # Produce random actions
        action_probs = epsilons / torch.full_like(q_values, num_actions, device=q_values.device)
        action_probs.scatter_(-1, greedy_actions, 1 - epsilons + epsilons / num_actions)
        action_dist = Categorical(probs=action_probs)
        return action_dist

    def init_extras(self):
        return {
            'rnn_state': torch.zeros(self.rnn_state_dim, dtype=torch.float32),
        }

    def forward_inference(self, batch: TensorDict, **kwargs):
        epsilons = self.get_epsilons(batch)
        q_values, new_state = self.get_q_values(batch)
        action_dist = self.get_dist_from_q_values(q_values, epsilons)
        actions = self.sample_actions_from_dist(batch, action_dist)
        return {
            'action': actions,
            'next': {
                'rnn_state': new_state,
            }
        }

    @torch.inference_mode()
    def burn_in(self, batch_burn_in):
        observation = batch_burn_in['observation']
        online_state = batch_burn_in['rnn_state'][:, :1]
        online_state = online_state.transpose(0, 1).contiguous()
        _, burn_in_state = self.model(observation, online_state)
        burn_in_state = burn_in_state.squeeze(0)
        valid_mask = batch_burn_in['valid'][:, -1:]
        burn_in_state = torch.where(
            valid_mask,
            burn_in_state,
            torch.zeros_like(burn_in_state),
        )
        return burn_in_state

    def forward_train(self, batch: TensorDict, **kwargs):
        if self.burn_in_length > 0:
            batch_burn_in, batch = batch[:, :self.burn_in_length], batch[:, self.burn_in_length:]
            burn_in_state = self.burn_in(batch_burn_in)
            batch['rnn_state'][:, 0] = burn_in_state
        curr_q_values, next_q_values = self.get_selected_values(batch)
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
