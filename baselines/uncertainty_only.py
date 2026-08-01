"""Abstain/widen based only on predictive scale."""

from .base import BaselineDecision, OnlineBaseline


class UncertaintyOnlyBaseline(OnlineBaseline):
    def __init__(self, model, uncertainty_threshold: float, widen_factor: float = 2.0, **kwargs):
        kwargs.pop("update_steps", None)
        super().__init__(model, update_steps=0, **kwargs)
        if uncertainty_threshold <= 0 or widen_factor < 1:
            raise ValueError("invalid uncertainty policy parameters")
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.widen_factor = float(widen_factor)

    def action_for_prediction(self, prediction, decision):
        abstain = float(prediction.scale.mean().detach().cpu()) > self.uncertainty_threshold
        return BaselineDecision(update=False, action="abstain" if abstain else "trust")


UncertaintyOnly = UncertaintyOnlyBaseline

