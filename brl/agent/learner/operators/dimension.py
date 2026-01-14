import torch
from torch import nn
from tensordict import TensorDict

from brl.agent.learner.operators.objective_base import Operator


class TrimLastTimestepOperator(Operator):
    """
    Trims the last timestep from the batch (e.g., for PPO GAE calculation).
    Also extracts 'next_value' from the original 'value' key before trimming.
    
    Effectively:
    next_values = batch['value'][:, 1:]
    batch = batch[:, :-1]
    batch['next_value'] = next_values
    """

    def __init__(self, value_key: str = "value", next_value_key: str = "next_value"):
        super().__init__()
        self.value_key = value_key
        self.next_value_key = next_value_key

    def forward(self, batch: TensorDict) -> tuple[TensorDict, None, dict[str, torch.Tensor]]:
        values = batch.get(self.value_key)
        # next_values corresponding to steps 0..T-1 are values at 1..T
        next_values = values[:, 1:]
        
        # Slice the batch to remove the last timestep
        # Note: slicing returns a view. Modifying a view by adding keys requires care.
        # We clone to ensure we have a mutable independent TensorDict.
        # Although this might incur memory overhead, it guarantees safety.
        # Optimization: If TensorDict supports setting keys on views, we can skip clone.
        # For now, we assume we might need to write to it.
        # But wait, next_values must be detached? Usually yes for target calculation? 
        # But PPO code: next_values = values[:, 1:].detach()
        # We should probably detach next_values if it's used as target.
        # But Operator should be generic. Let the user decide via another operator or logic.
        # But PPO GAE usually detaches next_values.
        # In PPOAgent.forward_train: curr_values, next_values = values[:, :-1], values[:, 1:].detach()
        
        # Let's detach next_values to be safe as it's typically for targets.
        next_values = next_values.detach()
        
        batch_trimmed = batch[:, :-1].clone()
        batch_trimmed.set(self.next_value_key, next_values)
        
        return batch_trimmed, None, {}


class ValidMaskedFlattenOperator(Operator):
    """
    Flattens the batch and masks it with 'valid'.
    Useful for concatenating metrics or handling RNN states if needed.
    Currently just a placeholder or basic flatten.
    """
    
    def __init__(self, valid_key: str = "valid"):
        super().__init__()
        self.valid_key = valid_key

    def forward(self, batch: TensorDict) -> tuple[TensorDict, None, dict[str, torch.Tensor]]:
        # This operator might change the batch topology significantly (flattening B, T -> B*T).
        # This is often done before Loss computation if we want to ignore batch structure.
        # But PPO usually keeps (B, T) or flattens.
        # The provided operators use masked_reduce which handles (B, T) and mask.
        # So maybe this is not needed for the current task.
        return batch, None, {}
