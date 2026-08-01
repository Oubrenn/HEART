"""End-to-end HEART stream execution shared by command-line entry points."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any

import torch

from data import ChronologicalStream, DelayedRevealQueue, LoadedSeries, MarginalBuffer
from heart import (
    ContextOnlyReferenceBuilder,
    ForecastStates,
    HEARTOnlineUpdater,
    HeartAction,
    HeartActionPolicy,
    SequentialEvidence,
)
from heart.proper_scores import gaussian_crps, gaussian_nll
from models import ForecastDistribution


ACTION_NAMES = ("trust", "revise", "abstain", "monitor")


def _selected_prediction(record: object, action: HeartAction, widen_factor: float) -> ForecastDistribution:
    if action is HeartAction.REVISE:
        return record.pred_q
    if action is HeartAction.ABSTAIN:
        prediction = record.pred_r
        return ForecastDistribution(
            mean=prediction.mean,
            scale=prediction.scale * widen_factor,
        )
    return record.pred_p


def _summary_json(summary: object) -> dict[str, Any]:
    return {
        "count": int(summary.count),
        "forecastability": summary.forecastability.value,
        "validity": summary.validity.value,
        "windows": [
            {
                "window": item.window,
                "samples": item.samples,
                "d_f_mean": item.forecastability.mean,
                "d_f_lower": item.forecastability.lower,
                "d_f_upper": item.forecastability.upper,
                "d_v_mean": item.validity.mean,
                "d_v_lower": item.validity.lower,
                "d_v_upper": item.validity.upper,
            }
            for item in summary.windows
        ],
    }


def _stream_metadata(
    *,
    event_count: int,
    expected_events: int,
    scored_coordinates: int,
    max_steps: int | None,
    action_counts: Counter[str],
) -> dict[str, Any]:
    action_names = tuple(sorted(set(ACTION_NAMES) | set(action_counts)))
    action_rates = {
        name: (None if event_count == 0 else action_counts.get(name, 0) / event_count)
        for name in action_names
    }
    return {
        "complete_run": event_count == expected_events,
        # The stream runner cannot attest how its model was pretrained. Entry
        # points must promote this to True only from recorded training metadata.
        "training_complete": False,
        "max_steps": None if max_steps is None else int(max_steps),
        "events_processed": int(event_count),
        "expected_events": int(expected_events),
        "scored_coordinates": int(scored_coordinates),
        "action_rates": action_rates,
    }


def run_heart_stream(
    *,
    challenger: torch.nn.Module,
    reference: torch.nn.Module,
    series: LoadedSeries,
    lookback: int,
    horizon: int,
    calibration: dict[str, float],
    device: torch.device | str,
    learning_rate: float = 1e-4,
    update_steps: int = 1,
    buffer_size: int = 336,
    alpha: float = 0.05,
    min_samples: int = 8,
    require_window_agreement: bool = True,
    widen_factor: float = 2.0,
    max_steps: int | None = None,
    truth_values: torch.Tensor | None = None,
    split: str = "test",
) -> dict[str, Any]:
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer or None")
    device = torch.device(device)
    challenger = challenger.to(device)
    reference = reference.to(device)
    states = ForecastStates.from_pretrained(challenger, reference)
    queue = DelayedRevealQueue()
    evidence = SequentialEvidence(
        lookback=lookback,
        clip_bound=float(calibration["clip_bound"]),
        alpha=alpha,
        utility_margin_f=float(calibration.get("utility_margin_f", 0.0)),
        utility_margin_v=float(calibration.get("utility_margin_v", 0.0)),
        min_samples=min_samples,
        require_window_agreement=require_window_agreement,
    )
    policy = HeartActionPolicy(widen_factor=widen_factor)
    optimizer_q = torch.optim.Adam(states.challenger.parameters(), lr=learning_rate)
    optimizer_r = torch.optim.Adam(states.reference.parameters(), lr=learning_rate)
    marginal = MarginalBuffer(series.channels, max_size=buffer_size)
    split_start, _ = series.boundaries.target_bounds(split)
    buffer_start = max(0, split_start - buffer_size)
    for timestamp in range(buffer_start, split_start):
        if bool(series.missing_mask[timestamp].any()):
            continue
        marginal.append(timestamp, series.values[timestamp], series.context[timestamp])
    reference_builder = ContextOnlyReferenceBuilder()
    updater = HEARTOnlineUpdater(
        states,
        queue,
        evidence,
        policy,
        challenger_optimizer=optimizer_q,
        reference_optimizer=optimizer_r,
        update_steps=update_steps,
        reference_builder=reference_builder,
        revealed_buffer=marginal,
    )
    stream = ChronologicalStream(
        series, lookback, horizon, truth_values=truth_values, split=split
    )
    initial = stream.initial_view()
    updater.issue(
        origin=initial.origin,
        history=initial.history.to(device),
        context=initial.future_context.to(device),
        target_times=initial.target_times,
    )
    issued_actions: dict[Any, HeartAction] = {initial.origin: HeartAction.MONITOR}
    action_counts: Counter[str] = Counter()
    events: list[dict[str, Any]] = []
    score_lists: dict[str, list[float]] = {
        "heart_nll": [],
        "heart_crps": [],
        "heart_mse": [],
        "heart_mae": [],
        "p_nll": [],
        "q_nll": [],
        "r_nll": [],
    }

    for step_index, tick in enumerate(stream):
        if max_steps is not None and step_index >= max_steps:
            break
        next_view = tick.next_view
        result = updater.step(
            current_time=tick.time,
            target=tick.truth.to(device),
            history=None if next_view is None else next_view.history.to(device),
            context=None if next_view is None else next_view.future_context.to(device),
            origin=None if next_view is None else next_view.origin,
            target_times=None if next_view is None else next_view.target_times,
            revealed_context=tick.context.to(device),
            label_available=not bool(series.missing_mask[tick.time].any()),
        )
        action_counts[result.action.value] += 1
        if next_view is not None:
            issued_actions[next_view.origin] = result.action

        selected_nll: list[float] = []
        for record, origin_scores in zip(result.revealed, result.origin_scores):
            issued_action = issued_actions.get(record.origin, HeartAction.MONITOR)
            prediction = _selected_prediction(record, issued_action, widen_factor)
            score_nll = float(gaussian_nll(prediction, record.target).detach().cpu())
            score_crps = float(gaussian_crps(prediction, record.target).detach().cpu())
            mse = float((prediction.mean - record.target).square().mean().detach().cpu())
            mae = float((prediction.mean - record.target).abs().mean().detach().cpu())
            selected_nll.append(score_nll)
            score_lists["heart_nll"].append(score_nll)
            score_lists["heart_crps"].append(score_crps)
            score_lists["heart_mse"].append(mse)
            score_lists["heart_mae"].append(mae)
            score_lists["p_nll"].append(origin_scores.score_p)
            score_lists["q_nll"].append(origin_scores.score_q)
            score_lists["r_nll"].append(origin_scores.score_r)

        events.append(
            {
                "time": int(tick.time),
                "label_available": not bool(series.missing_mask[tick.time].any()),
                "action": result.action.value,
                "revealed_origins": len(result.revealed),
                "d_f": result.d_f,
                "d_v": result.d_v,
                "heart_nll": None if not selected_nll else sum(selected_nll) / len(selected_nll),
                "updates_q": result.update_steps_q,
                "updates_r": result.update_steps_r,
                "revision_count": states.revision_count,
                "evidence": _summary_json(result.evidence),
            }
        )

    metrics = {
        key: (None if not values else sum(values) / len(values))
        for key, values in score_lists.items()
    }
    metrics["p95_nll"] = (
        None
        if not score_lists["heart_nll"]
        else float(torch.quantile(torch.tensor(score_lists["heart_nll"]), 0.95))
    )
    metrics["scored_coordinates"] = len(score_lists["heart_nll"])
    expected_events = stream.test_end - stream.test_start
    return {
        "protocol": "predict-reveal-score-diagnose-act-update",
        "split": split,
        "lookback": lookback,
        "horizon": horizon,
        "metrics": metrics,
        "actions": dict(action_counts),
        "revision_count": states.revision_count,
        "calibration": dict(calibration),
        "method_params": {
            "learning_rate": float(learning_rate),
            "update_steps": int(update_steps),
            "buffer_size": int(buffer_size),
            "alpha": float(alpha),
            "min_samples": int(min_samples),
            "require_window_agreement": bool(require_window_agreement),
            "widen_factor": float(widen_factor),
        },
        "score_series": {
            "nll": score_lists["heart_nll"],
            "mse": score_lists["heart_mse"],
            "mae": score_lists["heart_mae"],
        },
        **_stream_metadata(
            event_count=len(events),
            expected_events=expected_events,
            scored_coordinates=metrics["scored_coordinates"],
            max_steps=max_steps,
            action_counts=action_counts,
        ),
        "events": events,
    }


def run_baseline_stream(
    *,
    baseline: object,
    series: LoadedSeries,
    lookback: int,
    horizon: int,
    device: torch.device | str,
    widen_factor: float = 2.0,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Evaluate any baseline implementing the shared issue/step protocol."""

    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer or None")
    device = torch.device(device)
    stream = ChronologicalStream(series, lookback, horizon)
    initial = stream.initial_view()
    baseline.issue(
        origin=initial.origin,
        history=initial.history.to(device),
        context=initial.future_context.to(device),
        target_times=initial.target_times,
    )
    issued_actions: dict[Any, str] = {initial.origin: "trust"}
    action_counts: Counter[str] = Counter()
    nll_values: list[float] = []
    mse_values: list[float] = []
    mae_values: list[float] = []
    events: list[dict[str, Any]] = []
    for index, tick in enumerate(stream):
        if max_steps is not None and index >= max_steps:
            break
        view = tick.next_view
        result = baseline.step(
            current_time=tick.time,
            target=tick.truth.to(device),
            history=None if view is None else view.history.to(device),
            context=None if view is None else view.future_context.to(device),
            origin=None if view is None else view.origin,
            target_times=None if view is None else view.target_times,
        )
        action = result.decision.action if hasattr(result, "decision") else result.action
        action_counts[action] += 1
        if view is not None:
            issued_actions[view.origin] = action
        for record in result.revealed:
            issued = issued_actions.get(record.origin, "trust")
            prediction = record.pred_q if issued == "revise" else record.pred_p
            if issued == "abstain":
                prediction = ForecastDistribution(
                    mean=prediction.mean,
                    scale=prediction.scale * widen_factor,
                )
            nll_values.append(float(gaussian_nll(prediction, record.target).detach().cpu()))
            mse_values.append(float((prediction.mean - record.target).square().mean().detach().cpu()))
            mae_values.append(float((prediction.mean - record.target).abs().mean().detach().cpu()))
        events.append(
            {
                "time": int(tick.time),
                "action": action,
                "revealed_origins": len(result.revealed),
                "updated": bool(result.updated),
            }
        )
    metrics = {
        "nll": None if not nll_values else sum(nll_values) / len(nll_values),
        "p95_nll": (
            None
            if not nll_values
            else float(torch.quantile(torch.tensor(nll_values), 0.95))
        ),
        "mse": None if not mse_values else sum(mse_values) / len(mse_values),
        "mae": None if not mae_values else sum(mae_values) / len(mae_values),
        "scored_coordinates": len(nll_values),
    }
    expected_events = stream.test_end - stream.test_start
    return {
        "protocol": "predict-reveal-score-decision-update",
        "split": "test",
        "lookback": lookback,
        "horizon": horizon,
        "metrics": metrics,
        "actions": dict(action_counts),
        "revision_count": int(action_counts.get("revise", 0)),
        "score_series": {
            "nll": nll_values,
            "mse": mse_values,
            "mae": mae_values,
        },
        **_stream_metadata(
            event_count=len(events),
            expected_events=expected_events,
            scored_coordinates=metrics["scored_coordinates"],
            max_steps=max_steps,
            action_counts=action_counts,
        ),
        "events": events,
    }
