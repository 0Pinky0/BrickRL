from abc import abstractmethod, ABC
from typing import Dict

import torch
from tensordict import TensorDict
from torch import nn


class AgentBase(ABC):
    """
    Base class for all agents.

    An agent handles several torch modules, compatible with InferenceWorkers
    An agent may be stateful (for example, rnn states)
    """

    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
    ):
        # TODO: add support for multiple models
        self.model = model.to(device)
        self.device = device

    def __call__(self, batch: TensorDict, **kwargs) -> TensorDict | Dict:
        return self.explore(batch, **kwargs)

    @abstractmethod
    def exploit(self, batch: TensorDict, **kwargs) -> TensorDict | Dict:
        pass

    @abstractmethod
    def explore(self, batch: TensorDict, **kwargs) -> TensorDict | Dict:
        pass
