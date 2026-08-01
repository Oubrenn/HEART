"""Common interface and validation for probabilistic forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .distribution import ForecastDistribution


class ProbabilisticForecaster(nn.Module, ABC):
    """Base class for Gaussian multi-horizon forecasters."""

    def __init__(
        self,
        *,
        lookback: int | None,
        horizon: int,
        channels: int,
        context_features: int = 0,
        min_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        if lookback is not None and lookback <= 0:
            raise ValueError("lookback must be positive")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if context_features < 0:
            raise ValueError("context_features cannot be negative")
        if min_scale <= 0:
            raise ValueError("min_scale must be strictly positive")

        self.lookback = lookback
        self.horizon = int(horizon)
        self.channels = int(channels)
        self.context_features = int(context_features)
        self.min_scale = float(min_scale)

    @abstractmethod
    def forward(
        self, history: Tensor | None, context: Tensor | None = None
    ) -> ForecastDistribution:
        """Return Gaussian parameters for the requested forecast origin."""

    def predict_dist(
        self, history: Tensor | None, context: Tensor | None = None
    ) -> ForecastDistribution:
        """Shared inference entry point; gradients follow the caller's context."""

        return self.forward(history, context)

    def _positive_scale(self, raw_scale: Tensor) -> Tensor:
        return F.softplus(raw_scale) + self.min_scale

    def _distribution(self, mean: Tensor, raw_scale: Tensor) -> ForecastDistribution:
        expected_tail = (self.horizon, self.channels)
        if mean.ndim != 3 or tuple(mean.shape[1:]) != expected_tail:
            raise RuntimeError(
                f"mean head returned {tuple(mean.shape)}; expected [B, {self.horizon}, {self.channels}]"
            )
        if raw_scale.shape != mean.shape:
            raise RuntimeError(
                f"scale head returned {tuple(raw_scale.shape)}; expected {tuple(mean.shape)}"
            )
        return ForecastDistribution(mean=mean, scale=self._positive_scale(raw_scale))

    def _validate_history(self, history: Tensor | None) -> Tensor:
        if history is None:
            raise ValueError("history is required for this forecaster")
        if not isinstance(history, Tensor):
            raise TypeError("history must be a torch.Tensor")
        if history.ndim != 3:
            raise ValueError(
                f"history must have shape [batch, lookback, channels], got {tuple(history.shape)}"
            )
        expected = (self.lookback, self.channels)
        if tuple(history.shape[1:]) != expected:
            raise ValueError(
                f"history has trailing shape {tuple(history.shape[1:])}; expected {expected}"
            )
        if not torch.is_floating_point(history):
            raise TypeError("history must use a floating-point dtype")
        return history

    def _validate_context(
        self, context: Tensor | None, *, batch_size: int
    ) -> Tensor | None:
        if context is None:
            return None
        if not isinstance(context, Tensor):
            raise TypeError("context must be a torch.Tensor")
        if context.ndim != 3:
            raise ValueError(
                f"context must have shape [batch, horizon, features], got {tuple(context.shape)}"
            )
        expected = (batch_size, self.horizon, self.context_features)
        if tuple(context.shape) != expected:
            raise ValueError(
                f"context has shape {tuple(context.shape)}; expected {expected}"
            )
        if not torch.is_floating_point(context):
            raise TypeError("context must use a floating-point dtype")
        return context


def resolve_dimensions(
    *,
    lookback: int | None,
    horizon: int | None,
    channels: int | None,
    seq_len: int | None,
    pred_len: int | None,
    enc_in: int | None,
) -> tuple[int, int, int]:
    """Resolve HEART and Time-Series-Library dimension names consistently."""

    def resolve(primary: int | None, alias: int | None, name: str) -> int:
        if primary is None and alias is None:
            raise TypeError(f"missing required dimension: {name}")
        if primary is not None and alias is not None and primary != alias:
            raise ValueError(f"conflicting values for {name}: {primary} and {alias}")
        value = primary if primary is not None else alias
        assert value is not None
        return int(value)

    return (
        resolve(lookback, seq_len, "lookback/seq_len"),
        resolve(horizon, pred_len, "horizon/pred_len"),
        resolve(channels, enc_in, "channels/enc_in"),
    )
