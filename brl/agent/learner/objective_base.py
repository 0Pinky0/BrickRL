from abc import abstractmethod, ABC

import torch
from torch import nn
from tensordict import TensorDict

from brl.agent import BRLAgent


class LossModule(nn.Module, ABC):
    required_keys: list[str] = ...
    output_keys: list[str] = ['loss']

    def __init__(self, agent: BRLAgent):
        self.agent = agent
        super().__init__()

    @abstractmethod
    def forward(self, batch: TensorDict | dict[str, torch.Tensor]) -> TensorDict | dict[str, torch.Tensor]:
        ...
