"""
Shared Memory Model Weights
"""

from typing import Dict

import torch
import torch.multiprocessing as mp
from torch import nn


class SharedModelWeights:
    """
    Shared memory model weights for multi-process inference.

    Allows the learner to update weights that inference workers
    can periodically synchronize from.
    """

    def __init__(self, model: nn.Module):
        self._state_dict = {}
        self._lock = mp.Lock()
        self._version = torch.tensor([0], dtype=torch.long)
        self._version.share_memory_()

        # Create shared memory copies of model parameters
        for name, param in model.state_dict().items():
            shared_tensor = param.clone().cpu().share_memory_()
            self._state_dict[name] = shared_tensor

    @property
    def version(self) -> int:
        """Get current weight version."""
        with self._lock:
            return self._version.item()

    def update_weights(self, model: torch.nn.Module):
        """Update shared weights from model (called by learner)."""
        with self._lock:
            for name, param in model.state_dict().items():
                self._state_dict[name].copy_(param)
            self._version += 1

    def load_weights(self, model: torch.nn.Module) -> int:
        """Load shared weights into model (called by inference workers)."""
        with self._lock:
            model.load_state_dict(self._state_dict)
            return self._version.item()

    def get_state_dict(self) -> Dict[str, torch.Tensor]:
        """Get a copy of the current state dict."""
        with self._lock:
            return {k: v.clone() for k, v in self._state_dict.items()}
