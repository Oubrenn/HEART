"""ADWIN-style bounded-loss drift detector followed by an update."""

from __future__ import annotations

import math
from collections import deque

from .base import BaselineDecision, OnlineBaseline


class ADWINDetector:
    def __init__(self, delta: float = 0.002, min_window: int = 20, max_window: int = 512):
        if not 0 < delta < 1 or min_window < 4 or max_window < min_window:
            raise ValueError("invalid ADWIN parameters")
        self.delta = float(delta)
        self.min_window = int(min_window)
        self.values: deque[float] = deque(maxlen=max_window)

    def update(self, value: float) -> bool:
        self.values.append(float(value))
        n = len(self.values)
        if n < self.min_window:
            return False
        split = n // 2
        values = tuple(self.values)
        left, right = values[:split], values[split:]
        epsilon = math.sqrt(0.5 * math.log(4.0 / self.delta) * (1 / len(left) + 1 / len(right)))
        changed = abs(sum(left) / len(left) - sum(right) / len(right)) > epsilon
        if changed:
            self.values = deque(right, maxlen=self.values.maxlen)
        return changed


class ADWINUpdateBaseline(OnlineBaseline):
    def __init__(self, model, delta: float = 0.002, **kwargs):
        super().__init__(model, **kwargs)
        self.detector = ADWINDetector(delta=delta)

    def decide(self, loss, revealed):
        bounded = None if loss is None else 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, loss))))
        update = bounded is not None and self.detector.update(bounded)
        return BaselineDecision(update=update, action="revise" if update else "trust")


ADWINUpdate = ADWINUpdateBaseline
