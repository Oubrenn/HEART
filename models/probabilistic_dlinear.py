"""Probabilistic DLinear backed by the pinned Time-Series-Library source."""

from __future__ import annotations

from ._probabilistic_tslib import ProbabilisticTSLibForecaster
from ._tslib import load_tslib_model, tslib_config
from .probabilistic_base import resolve_dimensions


class ProbabilisticDLinear(ProbabilisticTSLibForecaster):
    def __init__(
        self,
        lookback: int | None = None,
        horizon: int | None = None,
        channels: int | None = None,
        context_features: int = 0,
        min_scale: float = 1e-4,
        moving_avg: int = 25,
        individual: bool = False,
        *,
        seq_len: int | None = None,
        pred_len: int | None = None,
        enc_in: int | None = None,
    ) -> None:
        lookback, horizon, channels = resolve_dimensions(
            lookback=lookback,
            horizon=horizon,
            channels=channels,
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
        )
        if moving_avg <= 0:
            raise ValueError("moving_avg must be positive")

        model_class = load_tslib_model("DLinear")
        config = tslib_config(
            seq_len=lookback,
            pred_len=horizon,
            enc_in=channels,
            moving_avg=int(moving_avg),
        )
        super().__init__(
            lookback=lookback,
            horizon=horizon,
            channels=channels,
            context_features=context_features,
            min_scale=min_scale,
            mean_backbone=model_class(config, individual=individual),
            scale_backbone=model_class(config, individual=individual),
        )


ProbDLinear = ProbabilisticDLinear
