import torch
from torch import nn
from tensordict import TensorDict

from brl.agent.learner.operators.objective_base import Operator
from brl.agent.utils import masked_reduce


class ValueLossOperator(Operator):
    """
    Computes Value Loss (MSE between target returns and current values).
    """

    def __init__(
        self,
        value_coef: float = 0.5,
        return_key: str = "return",
        value_key: str = "value",
        valid_key: str = "valid",
    ):
        super().__init__()
        self.value_coef = value_coef
        self.return_key = return_key
        self.value_key = value_key
        self.valid_key = valid_key

    def forward(self, batch: TensorDict) -> tuple[TensorDict, torch.Tensor, dict[str, torch.Tensor]]:
        returns = batch.get(self.return_key)
        values = batch.get(self.value_key)
        valids = batch.get(self.valid_key)

        value_loss = masked_reduce((returns - values) ** 2, valids)
        weighted_loss = self.value_coef * value_loss

        return batch, weighted_loss, {
            'value_loss': value_loss.detach(),
            'value_mean': values.detach().mean(),
        }


class QValueLossOperator(Operator):
    """
    Computes Q-Learning Loss (MSE between target Q and current Q).
    """

    def __init__(
        self,
        target_key: str = "target_q",
        pred_key: str = "curr_q",
        valid_key: str = "valid",
    ):
        super().__init__()
        self.target_key = target_key
        self.pred_key = pred_key
        self.valid_key = valid_key

    def forward(self, batch: TensorDict) -> tuple[TensorDict, torch.Tensor, dict[str, torch.Tensor]]:
        target_q = batch.get(self.target_key)
        curr_q = batch.get(self.pred_key)
        valids = batch.get(self.valid_key)

        td_error = curr_q - target_q
        q_loss = masked_reduce(torch.square(td_error), valids)

        return batch, q_loss, {
            'loss': q_loss.detach(),
            'mean_q': curr_q.detach().mean(),
            'td_error': masked_reduce(torch.abs(td_error), valids).detach(),
        }
