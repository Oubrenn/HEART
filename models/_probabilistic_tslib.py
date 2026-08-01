"""Shared probabilistic adapter for deterministic TSLib backbones."""

from __future__ import annotations

from torch import Tensor, nn

from .distribution import ForecastDistribution
from .probabilistic_base import ProbabilisticForecaster


class ProbabilisticTSLibForecaster(ProbabilisticForecaster):
    """Turn two matched deterministic TSLib heads into a Gaussian forecast."""

    def __init__(
        self,
        *,
        lookback: int,
        horizon: int,
        channels: int,
        context_features: int,
        min_scale: float,
        mean_backbone: nn.Module,
        scale_backbone: nn.Module,
    ) -> None:
        super().__init__(
            lookback=lookback,
            horizon=horizon,
            channels=channels,
            context_features=context_features,
            min_scale=min_scale,
        )
        self.mean_backbone = mean_backbone
        self.scale_backbone = scale_backbone
        self.context_head = (
            nn.Linear(context_features, 2 * channels)
            if context_features > 0
            else None
        )

    def _run_backbone(self, backbone: nn.Module, history: Tensor) -> Tensor:
        # These three pinned forecasting models do not consume decoder inputs.
        return backbone(history, None, None, None)

    def forward(
        self, history: Tensor | None, context: Tensor | None = None
    ) -> ForecastDistribution:
        history = self._validate_history(history)
        context = self._validate_context(context, batch_size=history.shape[0])

        mean = self._run_backbone(self.mean_backbone, history)
        raw_scale = self._run_backbone(self.scale_backbone, history)

        if context is not None and self.context_head is not None:
            context = context.to(device=mean.device, dtype=mean.dtype)
            mean_effect, scale_effect = self.context_head(context).chunk(2, dim=-1)
            mean = mean + mean_effect
            raw_scale = raw_scale + scale_effect

        return self._distribution(mean, raw_scale)
