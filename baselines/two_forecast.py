"""Two-forecast p/q ablation without a history-ablated reference."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch

from data.reveal_queue import DelayedRevealQueue
from heart.proper_scores import gaussian_nll


@dataclass(frozen=True)
class TwoForecastStepResult:
    timestamp: object
    d_v: float | None
    action: str
    updated: bool
    prediction: object | None
    revealed: object


class TwoForecastBaseline:
    def __init__(self, model, threshold: float = 0.0, learning_rate: float = 1e-4):
        self.deployed = deepcopy(model).requires_grad_(False).eval()
        self.challenger = deepcopy(model)
        self.threshold = float(threshold)
        self.optimizer = torch.optim.Adam(self.challenger.parameters(), lr=learning_rate)
        self.queue = DelayedRevealQueue()

    def issue(self, *, origin, history, context, target_times=None):
        if history.ndim == 2:
            history = history.unsqueeze(0)
        if context is not None and context.ndim == 2:
            context = context.unsqueeze(0)
        p = self.deployed.predict_dist(history, context).detach()
        q = self.challenger.predict_dist(history, context).detach()
        self.queue.push(
            origin=origin,
            pred_p=p,
            pred_q=q,
            pred_r=q,
            target_times=target_times,
            history=history,
            context=context,
        )
        return p, q

    def step(self, *, current_time, target, history=None, context=None, origin=None, target_times=None):
        revealed = self.queue.pop(current_time, target)
        differences = [
            float((gaussian_nll(item.pred_p, item.target) - gaussian_nll(item.pred_q, item.target)).detach().cpu())
            for item in revealed
        ]
        d_v = None if not differences else sum(differences) / len(differences)
        revise = d_v is not None and d_v > self.threshold
        if revise:
            self.deployed.load_state_dict(deepcopy(self.challenger.state_dict()), strict=True)
            self.deployed.requires_grad_(False).eval()
        if revealed:
            losses = []
            for item in revealed:
                distribution = self.challenger.predict_dist(item.history, item.context)
                losses.append(gaussian_nll(distribution.select_horizon(item.horizon_index), item.target))
            self.optimizer.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            self.optimizer.step()
        prediction = None
        if history is not None:
            p, q = self.issue(
                origin=current_time + 1 if origin is None else origin,
                history=history,
                context=context,
                target_times=target_times,
            )
            prediction = q if revise else p
        return TwoForecastStepResult(
            timestamp=current_time,
            d_v=d_v,
            action="revise" if revise else "trust",
            updated=bool(revealed),
            prediction=prediction,
            revealed=revealed,
        )


TwoForecast = TwoForecastBaseline
