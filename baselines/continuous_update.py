"""Update on every non-empty delayed reveal."""

from .base import BaselineDecision, OnlineBaseline


class ContinuousUpdateBaseline(OnlineBaseline):
    def decide(self, loss, revealed):
        return BaselineDecision(update=bool(revealed), action="revise" if revealed else "monitor")


ContinuousUpdate = ContinuousUpdateBaseline

