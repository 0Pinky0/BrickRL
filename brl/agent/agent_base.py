from abc import abstractmethod, ABC
from functools import wraps

import torch
from tensordict import TensorDict
from torch import nn

from .learner import LossModule


class BRLAgent(ABC):
    """
    Base class for all agents.

    An agent handles several torch modules, compatible with InferenceWorkers
    An agent may be stateful (for example, rnn states)
    """

    # 用于将返回的 dict 自动封装为 TensorDict，减少上层用户心智负担
    _AUTO_WRAP_METHODS = ('explore', 'exploit')

    def __init_subclass__(cls, **kwargs):
        """自动给子类的关键接口套上 TensorDict 输出包装，减少样板代码."""
        super().__init_subclass__(**kwargs)
        for name in cls._AUTO_WRAP_METHODS:
            fn = getattr(cls, name, None)
            # 跳过未实现或已经包装过的函数
            if fn is None or getattr(fn, '_auto_td_wrapped', False):
                continue
            wrapped = cls._to_tensordict(fn)
            wrapped = torch.inference_mode()(wrapped)
            wrapped._auto_td_wrapped = True  # 标记避免重复包装
            setattr(cls, name, wrapped)

    @staticmethod
    def _to_tensordict(fn):
        @wraps(fn)
        def wrapper(self, batch: TensorDict, *args, **kwargs):
            out = fn(self, batch, *args, **kwargs)
            return TensorDict(out, batch.batch_size, device='cpu')

        return wrapper

    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
    ):
        # TODO: add support for multiple models
        self.model = model.to(device)
        self.device = device

    @abstractmethod
    def get_loss_module(self) -> LossModule:
        pass

    @abstractmethod
    def forward_exploit(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        pass

    @abstractmethod
    def forward_explore(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        pass

    @abstractmethod
    def forward_train(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        pass
