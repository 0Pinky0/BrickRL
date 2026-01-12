from abc import abstractmethod, ABC
from functools import wraps
from typing import Iterable

import torch
from tensordict import TensorDict
from torch import nn


class BRLAgent(ABC, nn.Module):
    """
    Base class for all agents.

    An agent handles several torch modules, compatible with InferenceWorkers
    An agent may be stateful (for example, rnn states)
    """

    def __init__(
            self,
            model: nn.Module,
            device: torch.device,
            inference_only: bool = False,
    ):
        super().__init__()
        self.model = model.to(device)
        self.device = device
        if inference_only:
            for attr in self.get_non_inference_attributes():
                parts = attr.split(".")
                if not hasattr(self, parts[0]):
                    continue
                target_name = parts[0]
                target_obj = getattr(self, target_name)
                # Traverse from the next part on (if nested).
                for part in parts[1:]:
                    if not hasattr(target_obj, part):
                        target_obj = None
                        break
                    target_name = part
                    target_obj = getattr(target_obj, target_name)
                # Delete, if target is valid.
                if target_obj is not None:
                    delattr(self, target_name)

    @staticmethod
    def get_non_inference_attributes() -> Iterable[str]:
        return ()

    @staticmethod
    def sample_actions_maybe_greedy(
            batch: TensorDict,
            action_dist: torch.distributions.Distribution,
    ) -> torch.Tensor:
        worker_ids = batch.get('worker_id')
        greedy_actions = action_dist.mode
        random_actions = action_dist.sample()
        actions = torch.where(worker_ids < 0, greedy_actions, random_actions)
        return actions

    @abstractmethod
    def forward_inference(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        pass

    @abstractmethod
    def forward_train(self, batch: TensorDict, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pass

    def __init_subclass__(cls, **kwargs):
        """自动给子类的关键接口套上 TensorDict 输出包装，减少样板代码."""
        super().__init_subclass__(**kwargs)
        for name in ('forward_inference',):
            fn = getattr(cls, name, None)
            if fn is None or getattr(fn, '_wrapped', False):
                continue
            wrapped = cls._to_tensordict(fn)
            wrapped = torch.inference_mode()(wrapped)
            wrapped._wrapped = True
            setattr(cls, name, wrapped)
        for name in ('forward_train',):
            fn = getattr(cls, name, None)
            if fn is None or getattr(fn, '_wrapped', False):
                continue
            # wrapped = cls._to_tensordict(fn)
            wrapped = torch.enable_grad()(fn)
            wrapped._wrapped = True
            setattr(cls, name, wrapped)

    @staticmethod
    def _to_tensordict(fn):
        @wraps(fn)
        def wrapper(self, batch: TensorDict, *args, **kwargs):
            out = fn(self, batch, *args, **kwargs)
            return TensorDict(out, batch.batch_size, device='cpu')

        return wrapper
