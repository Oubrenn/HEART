"""Leakage-resistant context-only reference forecaster."""

from __future__ import annotations

from copy import deepcopy

from torch import Tensor, nn
from torch.nn import functional as F

from .distribution import ForecastDistribution
from .probabilistic_base import ProbabilisticForecaster


class ReferenceForecaster(ProbabilisticForecaster):
    """Forecast only from known context and revealed-buffer aggregate features.

    ``context`` is expected to contain the output of the causal reference input
    builder. A non-``None`` history is rejected explicitly so current target
    values cannot accidentally enter this diagnostic model.
    """

    def __init__(
        self,
        horizon: int,
        channels: int,
        context_features: int,
        hidden_size: int = 64,
        min_scale: float = 1e-4,
    ) -> None:
        if context_features <= 0:
            raise ValueError("ReferenceForecaster requires at least one context feature")
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        super().__init__(
            lookback=None,
            horizon=horizon,
            channels=channels,
            context_features=context_features,
            min_scale=min_scale,
        )
        self.head = nn.Sequential(
            nn.Linear(context_features, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * channels),
        )

    def forward(
        self, history: Tensor | None, context: Tensor | None = None
    ) -> ForecastDistribution:
        if history is not None:
            raise ValueError(
                "ReferenceForecaster forbids history; pass revealed aggregates in context"
            )
        if context is None:
            raise ValueError("context is required by ReferenceForecaster")
        if not isinstance(context, Tensor):
            raise TypeError("context must be a torch.Tensor")
        context = self._validate_context(context, batch_size=context.shape[0])
        assert context is not None
        parameters = self.head(context)
        mean, raw_scale = parameters.chunk(2, dim=-1)
        return self._distribution(mean, raw_scale)


ContextOnlyReferenceForecaster = ReferenceForecaster


class MatchedReferenceForecaster(ProbabilisticForecaster):
    """Context-only state using an independent copy of q's exact backbone."""

    def __init__(
        self,
        backbone: ProbabilisticForecaster,
        reference_context_features: int,
        hidden_size: int = 64,
    ) -> None:
        if backbone.lookback is None:
            raise ValueError("matched reference requires a history-based backbone")
        if reference_context_features <= 0 or hidden_size <= 0:
            raise ValueError("reference context and hidden dimensions must be positive")
        super().__init__(
            lookback=backbone.lookback,
            horizon=backbone.horizon,
            channels=backbone.channels,
            context_features=reference_context_features,
            min_scale=backbone.min_scale,
        )
        self.backbone = deepcopy(backbone)
        self.known_context_features = int(backbone.context_features)
        if self.known_context_features > reference_context_features:
            raise ValueError("reference context must include the backbone's known context")
        self.history_projection = nn.Sequential(
            nn.Linear(reference_context_features, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, backbone.channels),
        )
        self.scale_projection = nn.Linear(reference_context_features, backbone.channels)
        nn.init.zeros_(self.history_projection[-1].weight)
        nn.init.zeros_(self.history_projection[-1].bias)
        nn.init.zeros_(self.scale_projection.weight)
        nn.init.zeros_(self.scale_projection.bias)

    def forward(
        self, history: Tensor | None, context: Tensor | None = None
    ) -> ForecastDistribution:
        if history is not None:
            raise ValueError("matched reference forbids current target history")
        if context is None:
            raise ValueError("reference context is required")
        context = self._validate_context(context, batch_size=context.shape[0])
        assert context is not None and self.lookback is not None
        pseudo_future = self.history_projection(context)
        pseudo_history = pseudo_future
        if pseudo_history.shape[1] != self.lookback:
            pseudo_history = F.interpolate(
                pseudo_history.transpose(1, 2),
                size=self.lookback,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        known_context = (
            None
            if self.known_context_features == 0
            else context[..., : self.known_context_features]
        )
        # TSLib's iTransformer/PatchTST normalization uses an in-place divide
        # that is valid for ordinary inputs but cannot backpropagate into an
        # input-generating network. Keep the exact backbone trainable while the
        # context projection receives gradients through explicit output
        # residuals. No upstream source is modified.
        base = self.backbone.predict_dist(pseudo_history.detach(), known_context)
        log_scale_effect = self.scale_projection(context).clamp(-5.0, 5.0)
        return ForecastDistribution(
            mean=base.mean + pseudo_future,
            scale=base.scale * log_scale_effect.exp(),
        )


MatchedProbabilisticReference = MatchedReferenceForecaster
