"""Marginally matched forecast-error controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch

from .switch_ar import _generator_for


@dataclass(frozen=True)
class MatchedErrorPair:
    """Structured and order-destroyed errors with identical empirical marginals."""

    structured: torch.Tensor
    order_destroyed: torch.Tensor
    time_dim: int = -2

    def __post_init__(self) -> None:
        if self.structured.shape != self.order_destroyed.shape:
            raise ValueError("matched errors must have identical shapes")

    @property
    def unstructured(self) -> torch.Tensor:
        return self.order_destroyed

    def forecasts(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        target = torch.as_tensor(
            target, device=self.structured.device, dtype=self.structured.dtype
        )
        if target.shape != self.structured.shape:
            raise ValueError("target must match the error shape")
        return target + self.structured, target + self.order_destroyed

    def detach(self) -> "MatchedErrorPair":
        return MatchedErrorPair(
            self.structured.detach(), self.order_destroyed.detach(), self.time_dim
        )


def matched_error_pair(
    error: torch.Tensor,
    *,
    time_dim: int = -2,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> MatchedErrorPair:
    """Destroy temporal order by permutation without changing error values."""

    structured = torch.as_tensor(error)
    if structured.ndim < 1:
        raise ValueError("error must have at least one dimension")
    dimension = time_dim % structured.ndim
    if structured.shape[dimension] < 2:
        raise ValueError("the time dimension must contain at least two values")
    random = _generator_for(structured.device, seed, generator)
    order = torch.randperm(
        structured.shape[dimension], device=structured.device, generator=random
    )
    shuffled = structured.index_select(dimension, order)
    return MatchedErrorPair(structured.clone(), shuffled, time_dim)


def generate_matched_error_pair(
    shape: Sequence[int],
    *,
    autocorrelation: float = 0.8,
    scale: float = 1.0,
    time_dim: int = -2,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> MatchedErrorPair:
    """Generate AR(1) errors and an exactly marginal-matched shuffled control."""

    shape = tuple(int(value) for value in shape)
    if not shape or any(value < 1 for value in shape):
        raise ValueError("shape entries must be positive")
    if not -1 < autocorrelation < 1:
        raise ValueError("autocorrelation must lie inside (-1, 1)")
    if scale <= 0:
        raise ValueError("scale must be positive")
    target_device = torch.device("cpu" if device is None else device)
    dimension = time_dim % len(shape)
    if shape[dimension] < 2:
        raise ValueError("the time dimension must contain at least two values")
    random = _generator_for(target_device, seed, generator)
    innovation = torch.randn(
        shape, device=target_device, dtype=dtype, generator=random
    )
    structured = torch.empty_like(innovation)

    first = [slice(None)] * len(shape)
    first[dimension] = 0
    structured[tuple(first)] = float(scale) * innovation[tuple(first)]
    innovation_scale = float(scale) * (1.0 - float(autocorrelation) ** 2) ** 0.5
    for time_index in range(1, shape[dimension]):
        current = [slice(None)] * len(shape)
        previous = [slice(None)] * len(shape)
        current[dimension] = time_index
        previous[dimension] = time_index - 1
        structured[tuple(current)] = (
            float(autocorrelation) * structured[tuple(previous)]
            + innovation_scale * innovation[tuple(current)]
        )
    return matched_error_pair(
        structured, time_dim=time_dim, generator=random
    )


class MatchedErrorPairGenerator:
    """Reusable configuration wrapper for matched error controls."""

    def __init__(
        self,
        autocorrelation: float = 0.8,
        scale: float = 1.0,
        time_dim: int = -2,
    ) -> None:
        self.autocorrelation = float(autocorrelation)
        self.scale = float(scale)
        self.time_dim = int(time_dim)

    def generate(self, shape: Sequence[int], **kwargs) -> MatchedErrorPair:
        return generate_matched_error_pair(
            shape,
            autocorrelation=self.autocorrelation,
            scale=self.scale,
            time_dim=self.time_dim,
            **kwargs,
        )

    __call__ = generate


__all__ = [
    "MatchedErrorPair",
    "MatchedErrorPairGenerator",
    "generate_matched_error_pair",
    "matched_error_pair",
]
