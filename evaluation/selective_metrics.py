"""Risk-coverage summaries for abstaining probabilistic forecasts."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class SelectiveMetrics:
    aurc: float
    coverage: float
    selective_risk: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def risk_coverage_curve(
    losses: torch.Tensor,
    confidence: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    losses = torch.as_tensor(losses).detach().float().reshape(-1)
    confidence = torch.as_tensor(confidence).detach().float().reshape(-1)
    if losses.shape != confidence.shape or losses.numel() == 0:
        raise ValueError("losses and confidence must be non-empty and equally sized")
    valid = torch.isfinite(losses) & torch.isfinite(confidence)
    losses, confidence = losses[valid], confidence[valid]
    if losses.numel() == 0:
        raise ValueError("no finite observations")
    order = torch.argsort(confidence, descending=True, stable=True)
    ordered_loss = losses[order]
    risk = ordered_loss.cumsum(0) / torch.arange(
        1, ordered_loss.numel() + 1, dtype=ordered_loss.dtype
    )
    coverage = torch.arange(
        1, ordered_loss.numel() + 1, dtype=ordered_loss.dtype
    ) / ordered_loss.numel()
    return coverage, risk


def compute_selective_metrics(
    losses: torch.Tensor,
    confidence: torch.Tensor,
    *,
    retained: torch.Tensor | None = None,
) -> SelectiveMetrics:
    coverage_curve, risk_curve = risk_coverage_curve(losses, confidence)
    aurc = float(torch.trapezoid(risk_curve, coverage_curve).item())
    values = torch.as_tensor(losses).detach().float().reshape(-1)
    if retained is None:
        kept = torch.ones_like(values, dtype=torch.bool)
    else:
        kept = torch.as_tensor(retained).detach().bool().reshape(-1)
        if kept.shape != values.shape:
            raise ValueError("retained mask must match losses")
    valid = kept & torch.isfinite(values)
    selective_risk = float("nan") if not valid.any() else float(values[valid].mean())
    return SelectiveMetrics(
        aurc=aurc,
        coverage=float(valid.sum().item() / values.numel()),
        selective_risk=selective_risk,
        n=int(values.numel()),
    )


__all__ = ["SelectiveMetrics", "compute_selective_metrics", "risk_coverage_curve"]

