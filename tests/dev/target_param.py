from copy import deepcopy

from torch import nn
from brl.agent.utils import update_target_network

a = nn.Linear(128, 128)
b = deepcopy(a)

update_target_network(a, b, 0.95)
print(b)

