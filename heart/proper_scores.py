"""Proper scores for diagonal Gaussian forecasts."""

from __future__ import annotations

import math
from typing import Literal, Protocol

import torch
from torch import nn


class GaussianForecast(Protocol):
    mean: torch.Tensor
    scale: torch.Tensor


Reduction = Literal["none", "mean", "sum", "batchmean"]


def _validate(
    prediction: GaussianForecast, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean, scale = prediction.mean, prediction.scale
    if mean.shape != scale.shape:
        raise ValueError("forecast mean and scale must have identical shapes")
    if mean.ndim != 3:
        raise ValueError("forecast tensors must have shape [batch, horizon, channels]")
    target = torch.as_tensor(target, device=mean.device, dtype=mean.dtype)
    if target.shape != mean.shape:
        try:
            target = torch.broadcast_to(target, mean.shape)
        except RuntimeError as exc:
            raise ValueError("target is not broadcastable to the forecast shape") from exc
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
        raise ValueError("forecast parameters must be finite")
    if torch.any(scale <= 0):
        raise ValueError("Gaussian scale must be strictly positive")
    return mean, scale, target


def _reduce(score: torch.Tensor, reduction: Reduction) -> torch.Tensor:
    if reduction == "none":
        return score
    if reduction == "mean":
        return score.mean()
    if reduction == "sum":
        return score.sum()
    if reduction == "batchmean":
        return score.reshape(score.shape[0], -1).mean(dim=1)
    raise ValueError(f"unsupported reduction: {reduction!r}")


def gaussian_nll(
    prediction: GaussianForecast,
    target: torch.Tensor,
    reduction: Reduction = "mean",
    *,
    include_constant: bool = False,
) -> torch.Tensor:
    """Gaussian negative log likelihood from the HEART contract.

    The contract omits the additive ``log(2*pi)/2`` constant.  It can be
    requested for interoperability, but has no effect on score differences.
    """

    mean, scale, target = _validate(prediction, target)
    score = torch.log(scale) + 0.5 * ((target - mean) / scale).square()
    if include_constant:
        score = score + 0.5 * math.log(2.0 * math.pi)
    return _reduce(score, reduction)


def gaussian_crps(
    prediction: GaussianForecast,
    target: torch.Tensor,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Analytic CRPS for a univariate Gaussian at every forecast coordinate."""

    mean, scale, target = _validate(prediction, target)
    z = (target - mean) / scale
    sqrt_two = math.sqrt(2.0)
    normal_cdf = 0.5 * (1.0 + torch.erf(z / sqrt_two))
    normal_pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    score = scale * (
        z * (2.0 * normal_cdf - 1.0)
        + 2.0 * normal_pdf
        - 1.0 / math.sqrt(math.pi)
    )
    return _reduce(score, reduction)


def gaussian_nll_from_params(
    mean: torch.Tensor,
    scale: torch.Tensor,
    target: torch.Tensor,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    """Parameter-based convenience wrapper for tests and lightweight callers."""

    prediction = _GaussianParams(mean=mean, scale=scale)
    return gaussian_nll(prediction, target, reduction=reduction)


def gaussian_crps_from_params(
    mean: torch.Tensor,
    scale: torch.Tensor,
    target: torch.Tensor,
    reduction: Reduction = "mean",
) -> torch.Tensor:
    prediction = _GaussianParams(mean=mean, scale=scale)
    return gaussian_crps(prediction, target, reduction=reduction)


class _GaussianParams:
    def __init__(self, mean: torch.Tensor, scale: torch.Tensor) -> None:
        self.mean = mean
        self.scale = scale


proper_score = gaussian_nll


class GaussianNLLLoss(nn.Module):
    """``nn.Module`` wrapper around :func:`gaussian_nll`."""

    def __init__(self, reduction: Reduction = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, prediction: GaussianForecast, target: torch.Tensor) -> torch.Tensor:
        return gaussian_nll(prediction, target, reduction=self.reduction)


class GaussianCRPSLoss(nn.Module):
    """``nn.Module`` wrapper around the analytic Gaussian CRPS."""

    def __init__(self, reduction: Reduction = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, prediction: GaussianForecast, target: torch.Tensor) -> torch.Tensor:
        return gaussian_crps(prediction, target, reduction=self.reduction)


nll = gaussian_nll
crps = gaussian_crps
