"""Clocked chronological stream with no future targets in forecast views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from .dataset_loader import LoadedSeries
from .causal_window import origin_context


@dataclass(frozen=True)
class ForecastView:
    origin: int
    history: torch.Tensor
    history_context: torch.Tensor
    future_context: torch.Tensor
    target_times: torch.Tensor


@dataclass(frozen=True)
class StreamTick:
    time: int
    truth: torch.Tensor
    context: torch.Tensor
    next_view: ForecastView | None


class ChronologicalStream:
    """Expose test truths one timestamp at a time.

    `initial_view` is issued before the first test label is revealed. Each tick
    then reveals one truth and exposes at most one view for the next origin.
    """

    def __init__(
        self,
        series: LoadedSeries,
        lookback: int,
        horizon: int,
        truth_values: torch.Tensor | None = None,
        split: str = "test",
    ):
        self.series = series
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.split = str(split)
        self.test_start, self.test_end = series.boundaries.target_bounds(self.split)
        self.truth_values = series.values if truth_values is None else torch.as_tensor(truth_values)
        if self.truth_values.shape != series.values.shape:
            raise ValueError("truth_values must match the observed series shape")
        if self.test_start < lookback:
            raise ValueError("test split does not contain enough preceding history")

    def view(self, origin: int) -> ForecastView | None:
        if origin < self.test_start or origin + self.horizon > self.test_end:
            return None
        history_slice = slice(origin - self.lookback, origin)
        future_slice = slice(origin, origin + self.horizon)
        return ForecastView(
            origin=origin,
            history=self.series.values[history_slice],
            history_context=self.series.context[history_slice],
            future_context=origin_context(
                self.series, origin, self.lookback, self.horizon
            ),
            target_times=torch.arange(origin, origin + self.horizon, dtype=torch.long),
        )

    def initial_view(self) -> ForecastView:
        view = self.view(self.test_start)
        if view is None:
            raise ValueError("test split is shorter than the forecast horizon")
        return view

    def __iter__(self) -> Iterator[StreamTick]:
        for timestamp in range(self.test_start, self.test_end):
            yield StreamTick(
                time=timestamp,
                truth=self.truth_values[timestamp].clone(),
                context=self.series.context[timestamp].clone(),
                next_view=self.view(timestamp + 1),
            )
