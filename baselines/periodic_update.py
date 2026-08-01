"""Fixed-period online updates."""

from .base import BaselineDecision, OnlineBaseline


class PeriodicUpdateBaseline(OnlineBaseline):
    def __init__(self, model, period: int = 24, **kwargs):
        if period <= 0:
            raise ValueError("period must be positive")
        super().__init__(model, **kwargs)
        self.period = int(period)

    def decide(self, loss, revealed):
        update = bool(revealed) and self.observations % self.period == 0
        return BaselineDecision(update=update, action="revise" if update else "trust")


PeriodicUpdate = PeriodicUpdateBaseline

