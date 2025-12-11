import torch
from tensordict import TensorDict

td = TensorDict(
    {
        'obs': torch.ones(32, 10, 4),
        'reward': torch.zeros(32, 10),
    },
    batch_size=(32, 10)
)
# td.fill_('__all__', 1)
td.zero_()
td1 = td[1]
td1.zero_()

pass
