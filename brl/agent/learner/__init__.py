from brl.agent.learner.operators.objective_base import LossModule
from .composite_loss import (
    CompositeLoss,
    PolicyGradientLoss,
    ClippedPolicyLoss,
    ValueLoss,
    EntropyLoss,
    make_ppo_loss,
    make_a2c_loss,
)
