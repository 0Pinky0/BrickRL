import torch
from torch import nn


@torch.no_grad()
def init_target_network(
        main_net: nn.Module,
        target_net: nn.Module,
) -> None:
    """Initializes target network parameters from the main network.

    This copies parameter data and checks that target parameters are distinct
    from source parameters (no shared storage), similar to TorchRL's init.
    """
    source_params = list(main_net.parameters())
    target_params = list(target_net.parameters())
    if len(source_params) != len(target_params):
        raise ValueError(
            "main_net and target_net must have the same number of parameters."
        )

    found_distinct = False
    for target_param, source_param in zip(target_params, source_params):
        if target_param.data_ptr() != source_param.data_ptr():
            found_distinct = True
        target_param.data.copy_(source_param.data)

    if not found_distinct:
        raise RuntimeError(
            "Target and source parameters share storage. "
            "Create a distinct target network before initializing."
        )


@torch.no_grad()
def update_target_network(
        main_net: nn.Module,
        target_net: nn.Module,
        tau: float,
):
    """Updates a torch.nn.Module target network using Polyak averaging.

    .. code-block:: text

        new_target_net_weight = (
            tau * main_net_weight + (1.0 - tau) * current_target_net_weight
        )

    Args:
        main_net: The nn.Module to update from.
        target_net: The target network to update.
        tau: The tau value to use in the Polyak averaging formula.
    """
    # Use Polyak averaging with in-place lerp (TorchRL style).
    for target_param, source_param in zip(
        target_net.parameters(), main_net.parameters()
    ):
        target_param.lerp_(source_param, tau)


@torch.no_grad()
def update_target_network_prox(
        main_net: nn.Module,
        target_net: nn.Module,
        beta: float,
        w: float,
) -> float:
    """Updates a target network using proximal smoothing.

    .. code-block:: text

        w_new = 1 + beta * w
        theta_prox = (1 / w_new) * theta + (beta * w / w_new) * theta_prox
        w = w_new

    Args:
        main_net: The nn.Module to update from.
        target_net: The target network to update.
        beta: The beta value to use in the smoothing update.
        w: Current smoothing weight (state).

    Returns:
        Updated smoothing weight.
    """
    w_new = 1.0 + beta * w
    tau = 1.0 / w_new
    for target_param, source_param in zip(
        target_net.parameters(), main_net.parameters()
    ):
        target_param.lerp_(source_param, tau)
    return w_new
