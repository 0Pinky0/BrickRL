import torch


@torch.jit.script
def lambda_returns(
        rewards: torch.Tensor,
        next_values: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
        valids: torch.Tensor,
        gamma: float = 0.99,
        lambda_: float = 0.95,
        batch_first: bool = True,
) -> torch.Tensor:
    """Estimates a multistep truncated lambda return from a trajectory."""
    if batch_first:
        rewards = rewards.transpose(0, 1)
        next_values = next_values.transpose(0, 1)
        terminations = terminations.transpose(0, 1)
        truncations = truncations.transpose(0, 1)
        valids = valids.transpose(0, 1)

    rewards = rewards.float()
    next_values = next_values.float()
    # 0. Mask for specific timesteps
    # terminated: The following state is terminal state, mustn't bootstrap.
    # truncated: The following state should be bootstrapped, and lambda target should be reset.
    # invalid: This frame is not collected / the frame after truncation.
    terminations = terminations.float()
    truncations = truncations.float()
    valids = valids.float()
    # 1. Mixing factor of current bootstrap and future lambda target
    # Normal: (1 - lambda)
    # Truncated: 1.0
    # Terminated: 0.0
    bootstrap_coef = 1.0 - lambda_ * (1.0 - truncations)
    # 2. Whether accept lambda target
    # Normal: lambda
    # Truncated: 0.0
    # Terminated: 0.0
    continue_coef = lambda_ * (1.0 - truncations)

    returns = torch.empty_like(rewards)
    next_return = next_values[-1]
    # for t in reversed(range(rewards.shape[0]))
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ better readability, but `reversed` isn't supported by torch script
    for t in range(rewards.shape[0] - 1, -1, -1):
        current_return = rewards[t] + gamma * (1.0 - terminations[t]) * (
                bootstrap_coef[t] * next_values[t] + continue_coef[t] * next_return
        )
        current_return = current_return * valids[t]

        returns[t] = current_return
        next_return = current_return

    if batch_first:
        returns = returns.transpose(0, 1)

    return returns
