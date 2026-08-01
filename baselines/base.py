"""Shared leakage-resistant online baseline protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable

import torch
from torch import nn

from data.reveal_queue import DelayedRevealQueue, RevealBatch
from heart.proper_scores import gaussian_nll
from models import ForecastDistribution


@dataclass(frozen=True)
class BaselineDecision:
    update: bool
    action: str


@dataclass(frozen=True)
class BaselineStepResult:
    timestamp: Hashable
    losses: tuple[float, ...]
    decision: BaselineDecision
    updated: bool
    prediction: ForecastDistribution | None
    revealed: RevealBatch


def _batch(value: torch.Tensor | None) -> torch.Tensor | None:
    if value is None:
        return None
    if value.ndim == 2:
        return value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError("forecast inputs must have two or three dimensions")
    return value


class OnlineBaseline:
    """Score immutable forecasts before any optional model update."""

    def __init__(
        self,
        model: nn.Module,
        *,
        learning_rate: float = 1e-4,
        update_steps: int = 1,
    ) -> None:
        if update_steps < 0:
            raise ValueError("update_steps cannot be negative")
        self.model = model
        self.update_steps = int(update_steps)
        self.optimizer = (
            None
            if update_steps == 0
            else torch.optim.Adam(model.parameters(), lr=learning_rate)
        )
        self.queue = DelayedRevealQueue()
        self.observations = 0

    def decide(self, loss: float | None, revealed: RevealBatch) -> BaselineDecision:
        return BaselineDecision(update=False, action="trust")

    def action_for_prediction(
        self,
        prediction: ForecastDistribution,
        decision: BaselineDecision,
    ) -> BaselineDecision:
        return decision

    def issue(
        self,
        *,
        origin: Hashable,
        history: torch.Tensor,
        context: torch.Tensor | None,
        target_times: Iterable[Hashable] | torch.Tensor | None = None,
    ) -> ForecastDistribution:
        history, context = _batch(history), _batch(context)
        assert history is not None
        self.model.eval()
        prediction = self.model.predict_dist(history, context).detach()
        self.queue.push(
            origin=origin,
            pred_p=prediction,
            pred_q=prediction,
            pred_r=prediction,
            target_times=target_times,
            history=history,
            context=context,
        )
        return prediction

    def _update(self, revealed: RevealBatch) -> bool:
        if not revealed or self.optimizer is None or self.update_steps == 0:
            return False
        previous_mode = self.model.training
        self.model.train()
        try:
            for _ in range(self.update_steps):
                losses = []
                for record in revealed:
                    prediction = self.model.predict_dist(record.history, record.context)
                    coordinate = prediction.select_horizon(record.horizon_index)
                    losses.append(gaussian_nll(coordinate, record.target))
                loss = torch.stack(losses).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
        finally:
            self.model.train(previous_mode)
        return True

    def step(
        self,
        *,
        current_time: Hashable,
        target: torch.Tensor,
        history: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        origin: Hashable | None = None,
        target_times: Iterable[Hashable] | torch.Tensor | None = None,
    ) -> BaselineStepResult:
        revealed = self.queue.pop(current_time, target)
        losses = tuple(
            float(gaussian_nll(record.pred_p, record.target).detach().cpu())
            for record in revealed
        )
        mean_loss = None if not losses else sum(losses) / len(losses)
        self.observations += int(bool(revealed))
        decision = self.decide(mean_loss, revealed)
        updated = self._update(revealed) if decision.update else False
        prediction = None
        if history is not None:
            issue_origin = current_time + 1 if origin is None else origin
            prediction = self.issue(
                origin=issue_origin,
                history=history,
                context=context,
                target_times=target_times,
            )
            decision = self.action_for_prediction(prediction, decision)
        return BaselineStepResult(
            timestamp=current_time,
            losses=losses,
            decision=decision,
            updated=updated,
            prediction=prediction,
            revealed=revealed,
        )


__all__ = [
    "BaselineDecision",
    "BaselineStepResult",
    "OnlineBaseline",
]
