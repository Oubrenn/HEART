"""Update when pre-update proper loss exceeds a validation threshold."""

from .base import BaselineDecision, OnlineBaseline


class LossThresholdBaseline(OnlineBaseline):
    def __init__(self, model, threshold: float, **kwargs):
        super().__init__(model, **kwargs)
        self.threshold = float(threshold)

    def decide(self, loss, revealed):
        update = loss is not None and loss > self.threshold
        return BaselineDecision(update=update, action="revise" if update else "trust")


LossThresholdUpdate = LossThresholdBaseline

