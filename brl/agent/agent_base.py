import copy
from abc import abstractmethod, ABC
from functools import wraps
from typing import Iterable, Optional

import torch
from tensordict import TensorDict
from torch import nn

from .utils import update_target_network, init_target_network


class BRLAgent(ABC, nn.Module):
    """
    Base class for all agents.

    An agent handles several torch modules, compatible with InferenceWorkers
    An agent may be stateful (for example, rnn states)
    
    RNN State Support:
    - Agents can define `default_rnn_state` property for initial hidden states
    - `forward_inference` can return a "next_state" field in output dict
    - The "next_state" dict will be stored and passed as input in next step
    """

    def __init__(
            self,
            model: nn.Module,
            use_target_model: bool = False,
            target_model_tau: float = 0.95,
    ):
        super().__init__()
        self.model = model
        self.use_target_model = use_target_model
        self.target_model: Optional[nn.Module] = None
        self.target_model_tau = target_model_tau

    def get_model(self, use_target_model: bool = False) -> nn.Module:
        if self.target_model is None:
            return self.model
        return self.target_model if use_target_model else self.model

    def init_target_model(self):
        """Creates a (deep) copy of `main_net` (including synched weights)."""
        if not self.use_target_model or self.target_model is not None:
            return
        # Deepcopy the main net (this should already take care of synching all weights).
        self.target_model = copy.deepcopy(self.model)
        # Make the target net not trainable.
        self.target_model.requires_grad_(False)

    def maybe_update_target_model(self):
        if self.target_model is None:
            return
        update_target_network(self.model, self.target_model, self.target_model_tau)

    def to_inference_only(self):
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
        for p in self.model.parameters():
            p.requires_grad = False  # we don't train anything here
        self.model.eval()

    @property
    def device(self):
        # 尝试获取第一个参数的设备
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            # 如果模型没有参数，默认返回 cpu
            return torch.device('cpu')

    @staticmethod
    def get_non_inference_attributes() -> Iterable[str]:
        return ()

    def init_extras(self) -> Optional[dict[str, torch.Tensor]]:
        """
        Default RNN hidden state for new trajectories.
        
        Override this property in subclasses to provide initial RNN states.
        Return None for non-recurrent agents.
        
        Returns:
            Dict mapping state names to tensors with shape [hidden_dim, ...],
            or None if agent is not recurrent.
            
        Example:
            @property
            def default_rnn_state(self):
                return {
                    'lstm_h': torch.zeros(self.hidden_size),
                    'lstm_c': torch.zeros(self.hidden_size),
                }
        """
        return {}

    @staticmethod
    def sample_actions_from_dist(
            batch: TensorDict,
            action_dist: torch.distributions.Distribution,
    ) -> torch.Tensor:
        worker_ids = batch.get('worker_id')
        greedy_actions = action_dist.mode
        random_actions = action_dist.sample()
        # if worker_ids.ndim < greedy_actions.ndim:
        #     worker_ids.unsqueeze(-1)
        while worker_ids.ndim < random_actions.ndim:
            worker_ids = worker_ids.unsqueeze(-1)
        if worker_ids.shape != random_actions.shape:
            worker_ids = worker_ids.expand_as(random_actions)

        actions = torch.where(worker_ids < 0, greedy_actions, random_actions)
        return actions

    @abstractmethod
    def forward_inference(self, batch: TensorDict, **kwargs) -> dict[str, torch.Tensor]:
        """
        Forward pass for inference/rollout.
        
        Args:
            batch: TensorDict containing observations and optionally RNN states
                   RNN states are stored under "rnn_state/<state_name>" keys
                   
        Returns:
            Dict containing at minimum "action" key, and optionally:
            - 'log_prob': action log probabilities
            - 'value': state value estimates
            - 'next_state': dict of next RNN states (for recurrent agents)
            
        Example for recurrent agent:
            def forward_inference(self, batch):
                obs = batch["observation"]
                h = batch.get("rnn_state/lstm_h", self.default_rnn_state["lstm_h"])
                c = batch.get("rnn_state/lstm_c", self.default_rnn_state["lstm_c"])
                
                action, (new_h, new_c) = self.model(obs, (h, c))
                
                return {
                    'action': action,
                    'next': {'lstm_h': new_h, 'lstm_c': new_c}
                }
        """
        pass

    @abstractmethod
    def forward_train(self, batch: TensorDict, **kwargs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Forward pass for training.
        
        For recurrent agents with burn-in, the batch may contain:
        - 'burn_in': TensorDict with burn-in segment (run to warm up hidden states)
        - 'train': TensorDict with training segment
        - Or a flat trajectory if burn-in is handled separately
        
        Args:
            batch: TensorDict containing training data
            
        Returns:
            Tuple of (loss, metrics_dict)
        """
        pass

    def __init_subclass__(cls, **kwargs):
        """Convert agent outputs to tensordict automatically."""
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
