from typing import Dict

import torch
from tensordict import TensorDict
from torch import nn


class AgentBase:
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
        self.model = model.to(device)
        self.device = device

    def exploit(self, batch: TensorDict, **kwargs) -> TensorDict | Dict:
        pass

    def explore(self, batch: TensorDict, **kwargs) -> TensorDict | Dict:
        pass
