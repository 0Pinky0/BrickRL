from __future__ import annotations

from typing import Sequence

import torch


def broadcast_index_like(
        q_values: torch.Tensor,
        index: torch.Tensor,
        *,
        dim: int = -1,
        target_dim_size: int = 1,
) -> torch.Tensor:
    """
    Broadcast an index tensor to be compatible with `q_values` for gather-like ops.

    This is mainly to turn action indices shaped like `[... ]` (or `[... , 1]`)
    into a tensor shaped like `q_values.shape` but with `q_values.shape[dim]`
    replaced by `target_dim_size` (default 1).

    Typical use (select Q(s,a) from Q(s,*)):
        idx = broadcast_index_like(q_values, actions, dim=-1)  # [..., 1]
        q_sa = q_values.gather(-1, idx).squeeze(-1)            # [...]

    Works naturally for multi-agent tensors, e.g.:
        q_values: [T, B, N, A], actions: [T, B, N] -> idx: [T, B, N, 1]
    """
    if not isinstance(q_values, torch.Tensor) or not isinstance(index, torch.Tensor):
        raise TypeError("`q_values` and `index` must be torch.Tensors")

    q_ndim = q_values.ndim
    if q_ndim == 0:
        raise ValueError("`q_values` must have at least 1 dimension")

    dim = dim % q_ndim

    # Target shape matches q_values except at `dim`.
    target_shape = list(q_values.shape)
    target_shape[dim] = int(target_dim_size)

    # We want `index` to end up with the same ndim as q_values.
    # Common cases:
    # - index.ndim == q_ndim - 1 : missing the gather dim (most common)
    # - index.ndim == q_ndim     : already has gather dim (should be 1 / target_dim_size)
    if index.ndim == q_ndim - 1:
        index = index.unsqueeze(dim)
    elif index.ndim == q_ndim:
        if index.shape[dim] != target_shape[dim]:
            raise ValueError(
                f"`index.shape[{dim}]` must be {target_shape[dim]} (got {index.shape[dim]})"
            )
    elif index.ndim < q_ndim - 1:
        # Allow missing leading dims by left-padding with singleton dims,
        # then insert the gather dim.
        missing = (q_ndim - 1) - index.ndim
        index = index.reshape((1,) * missing + tuple(index.shape))
        index = index.unsqueeze(dim)
    else:
        raise ValueError(
            f"`index` has too many dims: index.ndim={index.ndim}, q_values.ndim={q_ndim}"
        )

    # Make sure broadcasting is possible. `.expand` is view-like (no copy).
    try:
        index = index.expand(*target_shape)
    except RuntimeError as e:
        raise ValueError(
            f"`index` with shape {tuple(index.shape)} is not broadcastable to {tuple(target_shape)}"
        ) from e

    return index


def q_at_actions(
        q_values: torch.Tensor,
        actions: torch.Tensor,
):
    """
    q_values: [..., num_actions]
    actions:  [...] (int64)
    returns:  [...]  selected Q-values
    """
    actions = broadcast_index_like(q_values, actions)
    q_selected = q_values.gather(-1, actions).squeeze(-1)
    return q_selected


def masked_reduce(
        x: torch.Tensor,
        mask: torch.Tensor,
        dim=None,
        reduce_with_sum: bool = False,
) -> torch.Tensor:
    x = torch.masked_select(x, mask)
    if reduce_with_sum:
        return torch.sum(x, dim=dim)
    else:
        return torch.mean(x, dim=dim)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None) -> torch.Tensor:
    """Mean with boolean mask; returns 0 if mask has no True."""
    x = x * mask
    denom = mask.sum(dim=dim).clamp_min(1.0)
    return x.sum(dim=dim) / denom