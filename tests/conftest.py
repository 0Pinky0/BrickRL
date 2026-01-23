import numpy as np
import pytest
import torch

from brl.runner.components import RolloutBuffer


@pytest.fixture
def sample_recipe():
    return {
        'observation': np.zeros((4,), dtype=np.float32),
        'action': np.zeros((), dtype=np.int64),
        'reward': torch.zeros((), dtype=torch.float32),
        'terminated': torch.zeros((), dtype=torch.bool),
        'truncated': torch.zeros((), dtype=torch.bool),
        'valid': torch.zeros((), dtype=torch.bool),
        'worker_id': torch.zeros((), dtype=torch.int64),
    }


@pytest.fixture
def rollout_buffer(sample_recipe):
    return RolloutBuffer(
        data_spec=sample_recipe,
        capacity=4,
        sequence_length=4,
    )
