import torch


@torch.jit.script
def lambda_returns(
        rewards: torch.Tensor,
        next_values: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
        valids: torch.Tensor,
        gamma: float = 0.997,
        lambda_: float = 0.8,
        batch_first: bool = True,
) -> torch.Tensor:
    """Estimates a multistep truncated lambda return from a trajectory."""
    terminations = terminations.float()
    truncations = truncations.float()
    valids = valids.float()
    if batch_first:
        rewards = rewards.transpose(0, 1)
        next_values = next_values.transpose(0, 1)
        terminations = terminations.transpose(0, 1)
        truncations = truncations.transpose(0, 1)
        valids = valids.transpose(0, 1)

    accumulate_coef = lambda_ * (1.0 - truncations)
    bootstrap_coef = 1.0 - accumulate_coef
    continue_coef = 1.0 - terminations

    returns = torch.empty_like(rewards)
    next_return = next_values[-1]
    for t in range(rewards.shape[0] - 1, -1, -1):
        current_return = valids[t] * (
                rewards[t]
                + gamma * (
                        next_values[t] * bootstrap_coef[t]
                        + next_return * accumulate_coef[t]
                ) * continue_coef[t]
        )
        returns[t] = current_return
        next_return = current_return

    if batch_first:
        returns = returns.transpose(0, 1)
    return returns
