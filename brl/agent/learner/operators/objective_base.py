from abc import abstractmethod, ABC
from typing import Optional, Tuple, Dict, TYPE_CHECKING

import torch
from torch import nn
from tensordict import TensorDict

if TYPE_CHECKING:
    from brl.agent.agent_base import BRLAgent


class Operator(nn.Module, ABC):
    """
    Base class for all operators.
    Operators perform operations on the batch (TensorDict) and optionally return a loss and metrics.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, batch: TensorDict) -> Tuple[TensorDict, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Args:
            batch: The input TensorDict.

        Returns:
            batch: The potentially modified TensorDict (or a new one).
            loss: A scalar tensor representing the loss component, or None if not applicable.
            metrics: A dictionary of metrics to log.
        """
        pass


class LossModule(nn.Module, ABC):
    required_keys: list[str] = []
    output_keys: list[str] = ['loss']

    def __init__(self, agent: 'BRLAgent'):
        self.agent = agent
        super().__init__()

    @abstractmethod
    def forward(self, batch: TensorDict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pass
