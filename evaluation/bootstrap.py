"""Cluster/bootstrap confidence intervals for stream-level results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch


@dataclass(frozen=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    replicates: int


def bootstrap_interval(
    values: Sequence[float] | torch.Tensor,
    *,
    statistic: Callable[[torch.Tensor], torch.Tensor] = torch.mean,
    replicates: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> BootstrapInterval:
    samples = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    samples = samples[torch.isfinite(samples)]
    if samples.numel() == 0 or replicates <= 0:
        raise ValueError("finite values and positive replicates are required")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(
        0,
        samples.numel(),
        (replicates, samples.numel()),
        generator=generator,
    )
    estimates = torch.stack([statistic(row) for row in samples[indices]])
    tail = (1.0 - confidence) / 2.0
    return BootstrapInterval(
        estimate=float(statistic(samples)),
        lower=float(torch.quantile(estimates, tail)),
        upper=float(torch.quantile(estimates, 1.0 - tail)),
        confidence=confidence,
        replicates=replicates,
    )


def paired_bootstrap_interval(
    left: Sequence[float] | torch.Tensor,
    right: Sequence[float] | torch.Tensor,
    **kwargs,
) -> BootstrapInterval:
    left_tensor = torch.as_tensor(left, dtype=torch.float64).reshape(-1)
    right_tensor = torch.as_tensor(right, dtype=torch.float64).reshape(-1)
    if left_tensor.shape != right_tensor.shape:
        raise ValueError("paired samples must have equal shape")
    return bootstrap_interval(left_tensor - right_tensor, **kwargs)


__all__ = ["BootstrapInterval", "bootstrap_interval", "paired_bootstrap_interval"]

