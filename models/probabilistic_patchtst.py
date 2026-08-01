"""Probabilistic PatchTST backed by the pinned Time-Series-Library source."""

from __future__ import annotations

from ._probabilistic_tslib import ProbabilisticTSLibForecaster
from ._tslib import load_tslib_model, tslib_config
from .probabilistic_base import resolve_dimensions


class ProbabilisticPatchTST(ProbabilisticTSLibForecaster):
    def __init__(
        self,
        lookback: int | None = None,
        horizon: int | None = None,
        channels: int | None = None,
        context_features: int = 0,
        min_scale: float = 1e-4,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        factor: int = 1,
        dropout: float = 0.1,
        activation: str = "gelu",
        patch_len: int = 16,
        stride: int = 8,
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
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model must be positive and divisible by n_heads")
        if e_layers <= 0 or d_ff <= 0:
            raise ValueError("e_layers and d_ff must be positive")
        if factor <= 0:
            raise ValueError("factor must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if patch_len <= 0 or stride <= 0:
            raise ValueError("patch_len and stride must be positive")
        if lookback + stride < patch_len:
            raise ValueError(
                "patch_len cannot exceed lookback plus the upstream right padding"
            )

        model_class = load_tslib_model("PatchTST")
        config = tslib_config(
            seq_len=lookback,
            pred_len=horizon,
            enc_in=channels,
            d_model=int(d_model),
            n_heads=int(n_heads),
            e_layers=int(e_layers),
            d_ff=int(d_ff),
            factor=int(factor),
            dropout=float(dropout),
            activation=activation,
        )
        super().__init__(
            lookback=lookback,
            horizon=horizon,
            channels=channels,
            context_features=context_features,
            min_scale=min_scale,
            mean_backbone=model_class(config, patch_len=patch_len, stride=stride),
            scale_backbone=model_class(config, patch_len=patch_len, stride=stride),
        )


ProbPatchTST = ProbabilisticPatchTST
