"""Leakage-resistant long-horizon windows."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .dataset_loader import LoadedSeries


def origin_context(
    series: LoadedSeries,
    origin: int,
    lookback: int,
    horizon: int,
) -> torch.Tensor:
    """Known future calendar plus past-only missing-pattern aggregates."""

    history_mask = series.missing_mask[origin - lookback : origin].float()
    missing_rate = history_mask.mean(dim=0).view(1, -1).expand(horizon, -1)
    future_calendar = series.context[origin : origin + horizon]
    return torch.cat((future_calendar, missing_rate), dim=-1)


@dataclass(frozen=True)
class CausalWindow:
    origin: int
    history: torch.Tensor
    history_context: torch.Tensor
    future_context: torch.Tensor
    target: torch.Tensor
    target_times: torch.Tensor


class CausalWindowDataset(Dataset[CausalWindow]):
    """TSLib-style windows whose targets never cross split boundaries."""

    def __init__(self, series: LoadedSeries, split: str, lookback: int, horizon: int):
        self.series = series
        self.split = split
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.origins = list(series.boundaries.origins(split, lookback, horizon))
        series.boundaries.assert_origins_causal(split, self.origins, lookback, horizon)

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, index: int) -> CausalWindow:
        origin = self.origins[index]
        history_slice = slice(origin - self.lookback, origin)
        target_slice = slice(origin, origin + self.horizon)
        return CausalWindow(
            origin=origin,
            history=self.series.values[history_slice],
            history_context=self.series.context[history_slice],
            future_context=origin_context(
                self.series, origin, self.lookback, self.horizon
            ),
            target=self.series.values[target_slice],
            target_times=torch.arange(origin, origin + self.horizon, dtype=torch.long),
        )
