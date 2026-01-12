import torch
from tensordict import TensorDict

from ..operators.objective_base import LossModule
from ...utils import q_at_actions, masked_reduce, value_transform, value_inv_transform, lambda_returns
from ... import DQNAgent


class DQNLoss(LossModule):
    agent: DQNAgent

    def __init__(
            self,
            agent: DQNAgent,
            gamma: float = 0.99,
            lambda_: float = 0.8,
            use_target_network: bool = False,
            use_value_transform: bool = True,
            target_epsilon: float = 0.01,
    ):
        super().__init__(agent)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.target_epsilon = target_epsilon
        self.use_value_transform = use_value_transform

    def get_q_values(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        # Evaluate q values
        q_values = self.agent.get_q_values(batch)
        curr_q_values, next_q_values = q_values[:, :-1], q_values[:, 1:].detach()
        # Get actions
        online_actions = batch.get('action')[:, :-1]
        target_actions, _ = self.agent.get_dist_from_q_values(next_q_values, self.target_epsilon)
        # Gather q values via actions
        online_q = q_at_actions(curr_q_values, online_actions)
        target_q = q_at_actions(next_q_values, target_actions)
        return online_q, target_q

    def forward(self, batch: TensorDict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        curr_q_values, next_q_values = self.get_q_values(batch)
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
