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

    lambdas = lambda_ * (1.0 - truncations)
    discounts = gamma * (1.0 - terminations)

    returns = torch.empty(
        (rewards.shape[0] + 1, rewards.shape[1]),
        dtype=rewards.dtype,
        device=rewards.device,
    )
    returns[-1] = next_values[-1]
    for t in range(rewards.shape[0] - 1, -1, -1):
        current_return = valids[t] * (
                rewards[t]
                + discounts[t] * (
                        returns[t + 1] * lambdas[t]
                        + next_values[t] * (1 - lambdas[t])
                )
        )
        returns[t] = current_return

    returns = returns[:-1]
    if batch_first:
        returns = returns.transpose(0, 1)
    return returns


@torch.jit.script
def gae_returns(
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
        valids: torch.Tensor,
        gamma: float = 0.997,
        lambda_: float = 0.8,
        batch_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimates GAE returns and advantages from a trajectory."""
    terminations = terminations.float()
    truncations = truncations.float()
    valids = valids.float()
    if batch_first:
        rewards = rewards.transpose(0, 1)
        values = values.transpose(0, 1)
        next_values = next_values.transpose(0, 1)
        terminations = terminations.transpose(0, 1)
        truncations = truncations.transpose(0, 1)
        valids = valids.transpose(0, 1)

    lambdas = lambda_ * (1.0 - truncations)
    discounts = gamma * (1.0 - terminations)

    deltas = rewards + discounts * next_values - values

    advantages = torch.empty(
        (rewards.shape[0] + 1, rewards.shape[1]),
        dtype=rewards.dtype,
        device=rewards.device,
    )
    advantages[-1] = 0.0
    for t in range(rewards.shape[0] - 1, -1, -1):
        advantages[t] = valids[t] * (
                deltas[t] + discounts[t] * lambdas[t] * advantages[t + 1]
        )

    advantages = advantages[:-1]
    returns = (advantages + values) * valids
    if batch_first:
        advantages = advantages.transpose(0, 1)
        returns = returns.transpose(0, 1)
    return returns, advantages


@torch.jit.script
def vtrace_returns(
        rewards: torch.Tensor,
        values: torch.Tensor,
        next_values: torch.Tensor,
        rhos: torch.Tensor,
        terminations: torch.Tensor,
        truncations: torch.Tensor,
        valids: torch.Tensor,
        gamma: float = 0.997,
        lambda_: float = 1.0,
        clip_rho_threshold: float = 1.0,
        clip_pg_rho_threshold: float = 1.0,
        batch_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimates V-trace returns and advantages from a trajectory."""
    terminations = terminations.float()
    truncations = truncations.float()
    valids = valids.float()
    rhos = rhos.float()
    if batch_first:
        rewards = rewards.transpose(0, 1)
        values = values.transpose(0, 1)
        next_values = next_values.transpose(0, 1)
        rhos = rhos.transpose(0, 1)
        terminations = terminations.transpose(0, 1)
        truncations = truncations.transpose(0, 1)
        valids = valids.transpose(0, 1)

    lambdas = lambda_ * (1.0 - truncations)
    discounts = gamma * (1.0 - terminations)

    cs = torch.clamp(rhos, max=1.0) * lambdas
    clipped_rhos = torch.clamp(rhos, max=clip_rho_threshold)

    td_errors = clipped_rhos * (rewards + discounts * next_values - values)

    errors = torch.empty(
        (rewards.shape[0] + 1, rewards.shape[1]),
        dtype=rewards.dtype,
        device=rewards.device,
    )
    errors[-1] = 0.0
    for t in range(rewards.shape[0] - 1, -1, -1):
        errors[t] = valids[t] * (td_errors[t] + discounts[t] * cs[t] * errors[t + 1])

    errors = errors[:-1]
    returns = (errors + values) * valids

    q_bootstrap = torch.cat(
        [
            lambdas[:-1] * returns[1:] + (1.0 - lambdas[:-1]) * values[1:],
            next_values[-1:],
        ],
        dim=0,
    )
    q_estimate = rewards + discounts * q_bootstrap
    clipped_pg_rhos = torch.clamp(rhos, max=clip_pg_rho_threshold)
    advantages = clipped_pg_rhos * (q_estimate - values) * valids

    if batch_first:
        returns = returns.transpose(0, 1)
        advantages = advantages.transpose(0, 1)
    return returns, advantages

