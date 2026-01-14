import torch
from torch import nn
from tensordict import TensorDict

from brl.agent.learner.operators.objective_base import Operator
from brl.agent.utils import masked_reduce


class PPOPolicyLossOperator(Operator):
    """
    Computes PPO Clip Policy Loss.
    """

    def __init__(
        self,
        clip_ratio: float = 0.2,
        use_dual_clip: bool = False,
        dual_clip_ratio: float = 3.0,
        log_prob_key: str = "log_prob",  # This is usually the OLD log prob from rollout
        new_log_prob_key: str = "new_log_prob",
        advantage_key: str = "advantage",
        valid_key: str = "valid",
    ):
        super().__init__()
        self.clip_ratio = clip_ratio
        self.use_dual_clip = use_dual_clip
        self.dual_clip_ratio = dual_clip_ratio
        
        self.log_prob_key = log_prob_key
        self.new_log_prob_key = new_log_prob_key
        self.advantage_key = advantage_key
        self.valid_key = valid_key

        self.clip_high = 1 + clip_ratio
        self.clip_low = 1 / self.clip_high

    def forward(self, batch: TensorDict) -> tuple[TensorDict, torch.Tensor, dict[str, torch.Tensor]]:
        old_log_prob = batch.get(self.log_prob_key)
        new_log_prob = batch.get(self.new_log_prob_key)
        advantages = batch.get(self.advantage_key)
        valids = batch.get(self.valid_key)

        ratio = torch.exp(new_log_prob - old_log_prob).clamp(0.05, 20.0)
        clipped_ratio = torch.clamp(ratio, self.clip_low, self.clip_high)
        surr1 = ratio * advantages
        surr2 = clipped_ratio * advantages
        
        if self.use_dual_clip:
            clip1 = torch.minimum(surr1, surr2)
            clip2 = torch.maximum(clip1, self.dual_clip_ratio * advantages)
            clipped_objective = torch.where(advantages < 0, clip2, clip1)
        else:
            clipped_objective = torch.minimum(surr1, surr2)

        policy_loss = torch.negative(
            masked_reduce(clipped_objective, valids)
        )

        with torch.no_grad():
            valid_ratio = valids.float().mean()
            clip_ratio_metric = masked_reduce((clipped_ratio != ratio).float(), valids)

        return batch, policy_loss, {
            'policy_loss': policy_loss.detach(),
            'valid_ratio': valid_ratio,
            'clip_ratio': clip_ratio_metric,
        }


class EntropyLossOperator(Operator):
    """
    Computes Entropy Loss.
    """

    def __init__(
        self,
        entropy_coef: float = 0.01,
        entropy_key: str = "entropy",
        valid_key: str = "valid",
    ):
        super().__init__()
        self.entropy_coef = entropy_coef
        self.entropy_key = entropy_key
        self.valid_key = valid_key

    def forward(self, batch: TensorDict) -> tuple[TensorDict, torch.Tensor, dict[str, torch.Tensor]]:
        entropy = batch.get(self.entropy_key)
        valids = batch.get(self.valid_key)

        entropy_loss = masked_reduce(entropy, valids)
        weighted_loss = -self.entropy_coef * entropy_loss

        return batch, weighted_loss, {
            'entropy': entropy_loss.detach(),
        }
