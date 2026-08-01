"""Leakage-resistant inputs for the history-ablated reference state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from models.distribution import ForecastDistribution


@dataclass(frozen=True)
class AggregateStatistics:
    mean: torch.Tensor
    scale: torch.Tensor


def _stats_from_buffer(
    revealed_buffer: Any,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> AggregateStatistics:
    if revealed_buffer is None:
        raise ValueError("a revealed-only buffer is required for aggregate statistics")

    if hasattr(revealed_buffer, "stats"):
        stats = revealed_buffer.stats(device=device)
        mean, scale = stats.mean, stats.scale
    elif isinstance(revealed_buffer, torch.Tensor):
        values = revealed_buffer.detach().to(device=device, dtype=dtype)
        if values.ndim == 0:
            raise ValueError("revealed values must have a channel dimension")
        values = values.reshape(-1, values.shape[-1])
        if values.shape[0] == 0:
            mean = torch.zeros(values.shape[-1], device=device, dtype=dtype)
            scale = torch.ones_like(mean)
        else:
            mean = values.mean(dim=0)
            scale = values.std(dim=0, unbiased=False).clamp_min(1e-4)
    else:
        raise TypeError("revealed_buffer must expose stats() or be a tensor")

    mean = torch.as_tensor(mean, device=device, dtype=dtype).detach().reshape(-1)
    scale = torch.as_tensor(scale, device=device, dtype=dtype).detach().reshape(-1)
    if mean.shape != scale.shape or torch.any(scale <= 0):
        raise ValueError("revealed aggregate mean/scale are invalid")
    return AggregateStatistics(mean=mean, scale=scale)


class ContextOnlyReferenceBuilder:
    """Append order-free revealed mean/variance to known-at-origin context.

    ``current_history`` exists solely as a guardrail: any non-``None`` value is
    rejected rather than silently masked or summarized.
    """

    def __init__(
        self,
        include_variance: bool = True,
        *,
        include_scale: bool | None = None,
    ) -> None:
        # ``include_scale`` is retained as a compatibility spelling.  The
        # emitted aggregate is variance, as required by the reference design.
        if include_scale is not None:
            include_variance = include_scale
        self.include_variance = bool(include_variance)
        self.include_scale = self.include_variance

    def build(
        self,
        *,
        context: torch.Tensor,
        revealed_buffer: Any,
        current_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if current_history is not None:
            raise ValueError("context-only reference must not receive current_history")
        if context.ndim != 3:
            raise ValueError("context must have shape [batch, horizon, features]")
        if not context.is_floating_point():
            context = context.float()

        stats = _stats_from_buffer(
            revealed_buffer,
            device=context.device,
            dtype=context.dtype,
        )
        batch, horizon, _ = context.shape
        mean = stats.mean.view(1, 1, -1).expand(batch, horizon, -1)
        aggregate_features = [mean]
        if self.include_variance:
            variance = stats.scale.square().view(1, 1, -1).expand(batch, horizon, -1)
            aggregate_features.append(variance)
        return torch.cat((context, *aggregate_features), dim=-1)

    def output_features(self, context_features: int, target_channels: int) -> int:
        multiplier = 2 if self.include_variance else 1
        return int(context_features) + multiplier * int(target_channels)


class ConditionalRandomizationSampler:
    """Draw exchangeable pseudo-histories from past revealed marginals only."""

    def __init__(self, lookback: int) -> None:
        if lookback <= 0:
            raise ValueError("lookback must be positive")
        self.lookback = int(lookback)

    def sample(
        self,
        *,
        context: torch.Tensor,
        revealed_buffer: Any,
        num_samples: int = 4,
        current_history: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if current_history is not None:
            raise ValueError("randomized reference must not inspect current_history")
        if context.ndim != 3:
            raise ValueError("context must have shape [batch, horizon, features]")
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not hasattr(revealed_buffer, "sample"):
            raise TypeError("revealed_buffer must expose sample()")

        batch = context.shape[0]
        sample_device = context.device
        if generator is not None:
            sample_device = torch.device(generator.device)
        draws = revealed_buffer.sample(
            length=self.lookback,
            num_samples=num_samples * batch,
            device=sample_device,
            generator=generator,
        )
        draws = draws.to(device=context.device, dtype=context.dtype)
        return draws.reshape(num_samples, batch, self.lookback, draws.shape[-1])


def average_distribution(distributions: list["ForecastDistribution"] | tuple["ForecastDistribution", ...]) -> "ForecastDistribution":
    """Moment-match an equally weighted mixture of Gaussian forecasts."""

    if not distributions:
        raise ValueError("at least one distribution is required")
    means = torch.stack([distribution.mean for distribution in distributions], dim=0)
    variances_plus_mean_sq = torch.stack(
        [distribution.scale.square() + distribution.mean.square() for distribution in distributions],
        dim=0,
    )
    mean = means.mean(dim=0)
    variance = (variances_plus_mean_sq.mean(dim=0) - mean.square()).clamp_min(1e-12)
    distribution_type = type(distributions[0])
    return distribution_type(mean=mean, scale=variance.sqrt())


HistoryAblationBuilder = ContextOnlyReferenceBuilder
MarginalHistorySampler = ConditionalRandomizationSampler
