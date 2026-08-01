"""Frozen source forecaster."""

from .base import OnlineBaseline


class FrozenBaseline(OnlineBaseline):
    def __init__(self, model, **kwargs):
        kwargs.pop("update_steps", None)
        super().__init__(model, update_steps=0, **kwargs)


Frozen = FrozenBaseline

