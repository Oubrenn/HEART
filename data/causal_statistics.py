"""Efficient past-only marginal statistics for offline windows."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BatchedMarginalStats:
    """One marginal mean and variance vector per forecast origin."""

    mean: torch.Tensor
    variance: torch.Tensor


class CausalPrefixMoments:
    """Precompute moments and query only values strictly before each origin.

    The prefix table is independent of batch order, so shuffled offline batches
    cannot accidentally share statistics from a later training origin.
    """

    def __init__(self, values: torch.Tensor, *, min_scale: float = 1e-4) -> None:
        values = torch.as_tensor(values).detach()
        if values.ndim != 2 or values.shape[1] < 1:
            raise ValueError("values must have shape [time, channels]")
        if not values.is_floating_point():
            values = values.float()
        if not bool(torch.isfinite(values).all()):
            raise ValueError("causal marginal values must be finite")
        if min_scale <= 0:
            raise ValueError("min_scale must be positive")

        values = values.to(device="cpu", dtype=torch.float64)
        zeros = torch.zeros(1, values.shape[1], dtype=torch.float64)
        self._sum = torch.cat((zeros, values.cumsum(dim=0)), dim=0)
        self._sum_squares = torch.cat(
            (zeros, values.square().cumsum(dim=0)), dim=0
        )
        self.length = int(values.shape[0])
        self.channels = int(values.shape[1])
        self.min_variance = float(min_scale) ** 2

    def before(
        self,
        origins: torch.Tensor,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> BatchedMarginalStats:
        """Return moments of ``values[:origin]`` for arbitrary batch origins."""

        origins = torch.as_tensor(origins).detach().to(device="cpu", dtype=torch.long)
        if origins.ndim != 1:
            raise ValueError("origins must be a one-dimensional integer tensor")
        if bool(((origins < 0) | (origins > self.length)).any()):
            raise ValueError("origins fall outside the precomputed value range")

        sums = self._sum.index_select(0, origins)
        sums_squares = self._sum_squares.index_select(0, origins)
        counts = origins.to(dtype=torch.float64).unsqueeze(-1)
        nonempty = counts > 0
        safe_counts = counts.clamp_min(1.0)
        mean = sums / safe_counts
        variance = (sums_squares / safe_counts - mean.square()).clamp_min(
            self.min_variance
        )
        mean = torch.where(nonempty, mean, torch.zeros_like(mean))
        variance = torch.where(nonempty, variance, torch.ones_like(variance))
        return BatchedMarginalStats(
            mean=mean.to(device=device, dtype=dtype),
            variance=variance.to(device=device, dtype=dtype),
        )

    def build_context(
        self,
        context: torch.Tensor,
        origins: torch.Tensor,
    ) -> torch.Tensor:
        """Append origin-specific past-only marginal moments to context."""

        if context.ndim != 3:
            raise ValueError("context must have shape [batch, horizon, features]")
        if len(origins) != context.shape[0]:
            raise ValueError("one origin is required for each context batch item")
        if not context.is_floating_point():
            context = context.float()
        stats = self.before(origins, device=context.device, dtype=context.dtype)
        horizon = context.shape[1]
        mean = stats.mean.unsqueeze(1).expand(-1, horizon, -1)
        variance = stats.variance.unsqueeze(1).expand(-1, horizon, -1)
        return torch.cat((context, mean, variance), dim=-1)
