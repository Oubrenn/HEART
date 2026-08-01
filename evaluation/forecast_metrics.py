"""Forecast quality metrics for point and Gaussian predictions.

The low-level functions return tensors on the forecast device.  Experiment
entry points can use :func:`compute_forecast_metrics` to obtain a compact,
JSON-friendly summary.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor


class GaussianForecast(Protocol):
    mean: Tensor
    scale: Tensor


Reduction = Literal["none", "mean", "sum", "batchmean"]


@dataclass(frozen=True)
class ForecastMetrics:
    """Scalar forecast metrics aggregated over valid target coordinates."""

    mse: float
    rmse: float
    mae: float
    nll: float
    crps: float
    coverage: float
    mean_interval_width: float
    interval_level: float
    n: int

    @property
    def interval_width(self) -> float:
        return self.mean_interval_width

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _forecast_tensors(
    prediction: GaussianForecast,
    target: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not hasattr(prediction, "mean") or not hasattr(prediction, "scale"):
        raise TypeError("prediction must expose mean and scale tensors")
    mean = prediction.mean
    scale = prediction.scale
    if not isinstance(mean, Tensor) or not isinstance(scale, Tensor):
        raise TypeError("prediction mean and scale must be torch.Tensor instances")
    if mean.shape != scale.shape:
        raise ValueError("forecast mean and scale must have identical shapes")
    if mean.ndim != 3:
        raise ValueError("forecast tensors must have shape [batch, horizon, channels]")
    if not mean.is_floating_point() or not scale.is_floating_point():
        raise TypeError("forecast tensors must use a floating-point dtype")
    if mean.device != scale.device:
        raise ValueError("forecast mean and scale must be on the same device")
    if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(scale).all()):
        raise ValueError("forecast parameters must be finite")
    if bool((scale <= 0).any()):
        raise ValueError("Gaussian scale must be strictly positive")

    target_tensor = torch.as_tensor(target, device=mean.device, dtype=mean.dtype)
    try:
        target_tensor = torch.broadcast_to(target_tensor, mean.shape)
    except RuntimeError as exc:
        raise ValueError("target is not broadcastable to the forecast shape") from exc

    valid = torch.isfinite(target_tensor)
    if mask is not None:
        mask_tensor = torch.as_tensor(mask, device=mean.device, dtype=torch.bool)
        try:
            mask_tensor = torch.broadcast_to(mask_tensor, mean.shape)
        except RuntimeError as exc:
            raise ValueError("mask is not broadcastable to the forecast shape") from exc
        valid = valid & mask_tensor
    if not bool(valid.any()):
        raise ValueError("no valid forecast coordinates remain after masking")
    return mean, scale, target_tensor, valid


def _point_tensors(
    prediction: Tensor | GaussianForecast,
    target: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    value = prediction.mean if hasattr(prediction, "mean") else prediction
    if not isinstance(value, Tensor):
        raise TypeError("prediction must be a tensor or expose a tensor mean")
    if not value.is_floating_point():
        raise TypeError("prediction must use a floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("prediction must be finite")
    target_tensor = torch.as_tensor(target, device=value.device, dtype=value.dtype)
    try:
        target_tensor = torch.broadcast_to(target_tensor, value.shape)
    except RuntimeError as exc:
        raise ValueError("target is not broadcastable to the prediction shape") from exc
    valid = torch.isfinite(target_tensor)
    if mask is not None:
        mask_tensor = torch.as_tensor(mask, device=value.device, dtype=torch.bool)
        try:
            mask_tensor = torch.broadcast_to(mask_tensor, value.shape)
        except RuntimeError as exc:
            raise ValueError("mask is not broadcastable to the prediction shape") from exc
        valid = valid & mask_tensor
    if not bool(valid.any()):
        raise ValueError("no valid forecast coordinates remain after masking")
    return value, target_tensor, valid


def _reduce(values: Tensor, valid: Tensor, reduction: Reduction) -> Tensor:
    if reduction == "none":
        nan = torch.full((), float("nan"), dtype=values.dtype, device=values.device)
        return torch.where(valid, values, nan)
    selected = values.masked_select(valid)
    if reduction == "mean":
        return selected.mean()
    if reduction == "sum":
        return selected.sum()
    if reduction == "batchmean":
        if values.ndim == 0:
            return selected.reshape(1)
        flattened = values.reshape(values.shape[0], -1)
        flat_valid = valid.reshape(values.shape[0], -1)
        counts = flat_valid.sum(dim=1)
        totals = torch.where(flat_valid, flattened, torch.zeros_like(flattened)).sum(dim=1)
        nan = torch.full_like(totals, float("nan"))
        return torch.where(counts > 0, totals / counts.clamp_min(1), nan)
    raise ValueError(f"unsupported reduction: {reduction!r}")


def mean_squared_error(
    prediction: Tensor | GaussianForecast,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
) -> Tensor:
    mean, target_tensor, valid = _point_tensors(prediction, target, mask)
    return _reduce((mean - target_tensor).square(), valid, reduction)


def root_mean_squared_error(
    prediction: Tensor | GaussianForecast,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
) -> Tensor:
    if reduction == "none":
        return mean_squared_error(prediction, target, reduction, mask=mask).sqrt()
    return mean_squared_error(prediction, target, reduction, mask=mask).sqrt()


def mean_absolute_error(
    prediction: Tensor | GaussianForecast,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
) -> Tensor:
    mean, target_tensor, valid = _point_tensors(prediction, target, mask)
    return _reduce((mean - target_tensor).abs(), valid, reduction)


def gaussian_nll(
    prediction: GaussianForecast,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
    include_constant: bool = False,
) -> Tensor:
    """Gaussian NLL using the constant-free HEART training convention."""

    mean, scale, target_tensor, valid = _forecast_tensors(prediction, target, mask)
    score = torch.log(scale) + 0.5 * ((target_tensor - mean) / scale).square()
    if include_constant:
        score = score + 0.5 * math.log(2.0 * math.pi)
    return _reduce(score, valid, reduction)


def gaussian_crps(
    prediction: GaussianForecast,
    target: Tensor,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
) -> Tensor:
    """Analytic CRPS for independent univariate Gaussian coordinates."""

    mean, scale, target_tensor, valid = _forecast_tensors(prediction, target, mask)
    z = (target_tensor - mean) / scale
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * z.square()) / math.sqrt(2.0 * math.pi)
    score = scale * (
        z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi)
    )
    return _reduce(score, valid, reduction)


def central_prediction_interval(
    prediction: GaussianForecast,
    level: float = 0.95,
) -> tuple[Tensor, Tensor]:
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    mean, scale, _, _ = _forecast_tensors(prediction, prediction.mean)
    probability = torch.as_tensor(level, dtype=mean.dtype, device=mean.device)
    z_score = math.sqrt(2.0) * torch.erfinv(probability)
    radius = z_score * scale
    return mean - radius, mean + radius


def interval_coverage(
    prediction: GaussianForecast,
    target: Tensor,
    level: float = 0.95,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
) -> Tensor:
    mean, _, target_tensor, valid = _forecast_tensors(prediction, target, mask)
    lower, upper = central_prediction_interval(prediction, level)
    covered = ((target_tensor >= lower) & (target_tensor <= upper)).to(mean.dtype)
    return _reduce(covered, valid, reduction)


def mean_interval_width(
    prediction: GaussianForecast,
    level: float = 0.95,
    reduction: Reduction = "mean",
    *,
    mask: Tensor | None = None,
) -> Tensor:
    mean, _, _, valid = _forecast_tensors(prediction, prediction.mean, mask)
    lower, upper = central_prediction_interval(prediction, level)
    return _reduce(upper - lower, valid.to(device=mean.device), reduction)


def compute_forecast_metrics(
    prediction: GaussianForecast,
    target: Tensor,
    *,
    interval_level: float = 0.95,
    mask: Tensor | None = None,
) -> ForecastMetrics:
    _, _, _, valid = _forecast_tensors(prediction, target, mask)

    def scalar(value: Tensor) -> float:
        return float(value.detach().cpu().item())

    mse_value = mean_squared_error(prediction, target, mask=mask)
    return ForecastMetrics(
        mse=scalar(mse_value),
        rmse=scalar(mse_value.sqrt()),
        mae=scalar(mean_absolute_error(prediction, target, mask=mask)),
        nll=scalar(gaussian_nll(prediction, target, mask=mask)),
        crps=scalar(gaussian_crps(prediction, target, mask=mask)),
        coverage=scalar(interval_coverage(prediction, target, interval_level, mask=mask)),
        mean_interval_width=scalar(
            mean_interval_width(prediction, interval_level, mask=mask)
        ),
        interval_level=float(interval_level),
        n=int(valid.sum().detach().cpu().item()),
    )


def forecast_metrics(
    prediction: GaussianForecast,
    target: Tensor,
    *,
    interval_level: float = 0.95,
    mask: Tensor | None = None,
) -> dict[str, float | int]:
    """Dictionary-returning convenience wrapper for experiment loggers."""

    return compute_forecast_metrics(
        prediction,
        target,
        interval_level=interval_level,
        mask=mask,
    ).as_dict()


mse = mean_squared_error
rmse = root_mean_squared_error
mae = mean_absolute_error
nll = gaussian_nll
crps = gaussian_crps
prediction_interval = central_prediction_interval
coverage = interval_coverage
interval_width = mean_interval_width


__all__ = [
    "ForecastMetrics",
    "central_prediction_interval",
    "compute_forecast_metrics",
    "coverage",
    "crps",
    "forecast_metrics",
    "gaussian_crps",
    "gaussian_nll",
    "interval_coverage",
    "interval_width",
    "mae",
    "mean_absolute_error",
    "mean_interval_width",
    "mean_squared_error",
    "mse",
    "nll",
    "prediction_interval",
    "rmse",
    "root_mean_squared_error",
]
