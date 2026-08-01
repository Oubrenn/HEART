"""Causal TAFAS-style partial-label adaptation without batch replay leakage."""

from __future__ import annotations

import torch

from .base import BaselineDecision
from .continuous_update import ContinuousUpdateBaseline


class TAFASBaseline(ContinuousUpdateBaseline):
    """Estimate a period from history and adapt only after revealed labels."""

    def __init__(self, model, period_multiplier: int = 1, **kwargs):
        if period_multiplier <= 0:
            raise ValueError("period_multiplier must be positive")
        super().__init__(model, **kwargs)
        self.period_multiplier = int(period_multiplier)
        self.period = 1
        self._since_update = 0

    @staticmethod
    def estimate_period(history: torch.Tensor) -> int:
        values = history[0] if history.ndim == 3 else history
        centered = values - values.mean(dim=0, keepdim=True)
        amplitude = torch.fft.rfft(centered, dim=0).abs()
        if amplitude.shape[0] <= 1:
            return 1
        amplitude[0] = 0
        frequency = int(amplitude.mean(dim=1).argmax().item())
        return max(1, values.shape[0] // max(1, frequency))

    def issue(self, *, history, **kwargs):
        self.period = self.estimate_period(history) * self.period_multiplier
        return super().issue(history=history, **kwargs)

    def decide(self, loss, revealed):
        self._since_update += int(bool(revealed))
        update = bool(revealed) and self._since_update >= self.period
        if update:
            self._since_update = 0
        return BaselineDecision(update=update, action="revise" if update else "trust")


TAFASWrapper = TAFASBaseline

