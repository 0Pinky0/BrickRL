"""
In BrickRL, models are pure semantic Torch Modules that should be available to use out of the box.
"""

from .composable_model import (
    ComposableModel,
    ActorCriticModel,
    QValueModel,
    EncoderProtocol,
    TorsoProtocol,
    HeadProtocol,
)