import torch
from tensordict import TensorDict

from ..objective_base import LossModule
from ..utils import lambda_returns, q_at_actions, masked_reduce
from ...agent.dqn_agent import DQNAgent


class DQNLoss(LossModule):
    agent: DQNAgent

    def __init__(
            self,
            agent: DQNAgent,
            gamma: float = 0.99,
            lambda_: float = 0.8,
            use_target_network: bool = False,
            q_value_transform: bool = False,
            target_epsilon: float = 0.01,
    ):
        super().__init__(agent)
        self.gamma = gamma
        self.lambda_ = lambda_
        self.target_epsilon = target_epsilon

    def get_q_values(self, batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        # Evaluate q values
        q_values = self.agent.get_q_values(batch)
        cur_q_values, next_q_values = q_values[:, :-1], q_values[:, 1:].detach()
        # Get actions
        online_actions = batch.get('action')[:, :-1]
        target_actions, _ = self.agent.sample_action_from_q(next_q_values, self.target_epsilon)
        # Gather q values via actions
        online_q = q_at_actions(cur_q_values, online_actions)
        target_q = q_at_actions(next_q_values, target_actions)
        return online_q, target_q

    def forward(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        cur_q_values, next_q_values = self.get_q_values(batch)
        # Last step is only for terminal state
        batch = batch[:, :-1]
        rewards = batch.get('reward')
        terminated = batch.get('terminated')
        truncated = batch.get('truncated')
        valids = batch.get('valid')

        with torch.no_grad():
            target_q = lambda_returns(
                rewards,
                next_q_values,
                terminated,
                truncated,
                valids,
                gamma=self.gamma,
                lambda_=self.lambda_,
            ).detach()

        td_error = target_q - cur_q_values
        q_loss = masked_reduce(torch.square(td_error), valids, )
        with torch.no_grad():
            mean_q = masked_reduce(cur_q_values, valids)
        return {
            'loss': q_loss,
            'mean_q': mean_q,
        }
