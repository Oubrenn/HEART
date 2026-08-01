"""Leakage-resistant online execution of the HEART protocol."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Hashable, Iterable, Literal, Mapping

import torch
from torch import nn

from data.reveal_queue import DelayedRevealQueue, RevealBatch, RevealedForecast

from .action_policy import ActionOutput, HeartAction, HeartActionPolicy
from .forecast_states import ForecastStates, ForecastTriplet
from .proper_scores import gaussian_nll
from .sequential_evidence import EvidenceSummary, SequentialEvidence


PHASE_ORDER = (
    "reveal",
    "score",
    "evidence",
    "action",
    "update",
    "predict",
    "enqueue",
)


@dataclass(frozen=True)
class OriginScores:
    origin: Hashable
    horizon_index: int
    score_p: float
    score_q: float
    score_r: float

    @property
    def d_f(self) -> float:
        return self.score_r - self.score_q

    @property
    def d_v(self) -> float:
        return self.score_p - self.score_q


@dataclass(frozen=True)
class OnlineStepResult:
    timestamp: Hashable
    revealed: RevealBatch
    origin_scores: tuple[OriginScores, ...]
    d_f: float | None
    d_v: float | None
    evidence: EvidenceSummary
    action: HeartAction
    update_steps_q: int
    update_steps_r: int
    forecasts: ForecastTriplet | None
    output: ActionOutput | None
    phase_order: tuple[str, ...] = PHASE_ORDER


LossBuilder = Callable[[nn.Module, RevealBatch, Literal["challenger", "reference"]], torch.Tensor]
ScoreFunction = Callable[..., torch.Tensor]


def _optimizer_parameter_ids(optimizer: torch.optim.Optimizer | None) -> set[int]:
    if optimizer is None:
        return set()
    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


def _module_parameter_ids(module: nn.Module) -> set[int]:
    return {id(parameter) for parameter in module.parameters()}


def _state_dict_to_cpu(module: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, tensor.detach().cpu().clone())
        for name, tensor in module.state_dict().items()
    )


def _value_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return {key: _value_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_value_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_value_to_cpu(item) for item in value)
    return deepcopy(value)


def _gradient_snapshot(module: nn.Module) -> dict[str, torch.Tensor | None]:
    return {
        name: None if parameter.grad is None else parameter.grad.detach().cpu().clone()
        for name, parameter in module.named_parameters()
    }


def _restore_gradients(
    module: nn.Module, snapshot: Mapping[str, torch.Tensor | None]
) -> None:
    parameters = dict(module.named_parameters())
    if parameters.keys() != snapshot.keys():
        raise RuntimeError("module parameters changed during an online transaction")
    for name, gradient in snapshot.items():
        parameter = parameters[name]
        parameter.grad = (
            None
            if gradient is None
            else gradient.to(device=parameter.device, dtype=parameter.dtype).clone()
        )


def _object_dict_snapshot(value: object | None, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    state = getattr(value, "__dict__", None)
    if not isinstance(state, dict):
        raise TypeError(f"{name} must expose Python object state for transactional updates")
    return deepcopy(state)


def _restore_object_dict(value: object | None, snapshot: dict[str, Any] | None) -> None:
    if value is None or snapshot is None:
        return
    state = getattr(value, "__dict__", None)
    if not isinstance(state, dict):
        raise RuntimeError("transactional object no longer exposes restorable state")
    state.clear()
    state.update(snapshot)


@dataclass
class _UpdateSnapshot:
    challenger_state: OrderedDict[str, torch.Tensor]
    reference_state: OrderedDict[str, torch.Tensor]
    challenger_optimizer_state: dict[str, Any]
    reference_optimizer_state: dict[str, Any]
    challenger_gradients: dict[str, torch.Tensor | None]
    reference_gradients: dict[str, torch.Tensor | None]


class _StepTransaction:
    """Rollback journal for all mutable state touched by one online step."""

    def __init__(self, updater: "HEARTOnlineUpdater") -> None:
        self.updater = updater
        self.queue = updater.reveal_queue.transaction_snapshot()
        self.evidence = _object_dict_snapshot(updater.evidence, "evidence")
        self.revealed_buffer = _object_dict_snapshot(
            updater.revealed_buffer, "revealed_buffer"
        )
        self.training_modes = (
            updater.states.training,
            updater.states.deployed.training,
            updater.states.challenger.training,
            updater.states.reference.training,
        )
        self.cpu_rng = torch.get_rng_state().clone()
        self.cuda_rng = (
            tuple(state.clone() for state in torch.cuda.get_rng_state_all())
            if torch.cuda.is_initialized()
            else None
        )
        self.deployed: object | None = None
        self.updates: _UpdateSnapshot | None = None

    def capture_deployed(self) -> None:
        if self.deployed is None:
            self.deployed = self.updater.states.deployed_transaction_snapshot()

    def capture_updates(self) -> None:
        if self.updates is not None:
            return
        q_optimizer = self.updater.challenger_optimizer
        r_optimizer = self.updater.reference_optimizer
        if q_optimizer is None or r_optimizer is None:
            return
        self.updates = _UpdateSnapshot(
            challenger_state=_state_dict_to_cpu(self.updater.states.challenger),
            reference_state=_state_dict_to_cpu(self.updater.states.reference),
            challenger_optimizer_state=_value_to_cpu(q_optimizer.state_dict()),
            reference_optimizer_state=_value_to_cpu(r_optimizer.state_dict()),
            challenger_gradients=_gradient_snapshot(self.updater.states.challenger),
            reference_gradients=_gradient_snapshot(self.updater.states.reference),
        )

    def rollback(self) -> None:
        updater = self.updater
        if self.updates is not None:
            q_optimizer = updater.challenger_optimizer
            r_optimizer = updater.reference_optimizer
            if q_optimizer is None or r_optimizer is None:
                raise RuntimeError("online optimizers disappeared during a transaction")
            updater.states.challenger.load_state_dict(
                self.updates.challenger_state, strict=True
            )
            updater.states.reference.load_state_dict(
                self.updates.reference_state, strict=True
            )
            q_optimizer.load_state_dict(self.updates.challenger_optimizer_state)
            r_optimizer.load_state_dict(self.updates.reference_optimizer_state)
            _restore_gradients(
                updater.states.challenger, self.updates.challenger_gradients
            )
            _restore_gradients(
                updater.states.reference, self.updates.reference_gradients
            )
        if self.deployed is not None:
            updater.states.restore_deployed_transaction_snapshot(self.deployed)
        updater.reveal_queue.restore_transaction_snapshot(self.queue)
        _restore_object_dict(updater.evidence, self.evidence)
        _restore_object_dict(updater.revealed_buffer, self.revealed_buffer)

        states_mode, _, challenger_mode, reference_mode = self.training_modes
        updater.states.training = states_mode
        updater.states.challenger.train(challenger_mode)
        updater.states.reference.train(reference_mode)
        updater.states.freeze_deployed()
        torch.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state_all(list(self.cuda_rng))


def _batched_history(history: torch.Tensor) -> torch.Tensor:
    if history.ndim == 2:
        return history.unsqueeze(0)
    if history.ndim != 3:
        raise ValueError("history must have shape [lookback, channels] or [batch, lookback, channels]")
    return history


def _batched_context(context: torch.Tensor | None) -> torch.Tensor | None:
    if context is None:
        return None
    if context.ndim == 2:
        return context.unsqueeze(0)
    if context.ndim != 3:
        raise ValueError("context must have shape [horizon, features] or [batch, horizon, features]")
    return context


def _select_horizon(distribution: object, index: int) -> object:
    if hasattr(distribution, "select_horizon"):
        return distribution.select_horizon(index)
    distribution_type = type(distribution)
    return distribution_type(
        mean=distribution.mean[:, index : index + 1, :],
        scale=distribution.scale[:, index : index + 1, :],
    )


class HEARTOnlineUpdater:
    """Execute reveal-score-evidence-action-update-predict-enqueue exactly."""

    def __init__(
        self,
        states: ForecastStates,
        reveal_queue: DelayedRevealQueue,
        evidence: SequentialEvidence,
        policy: HeartActionPolicy,
        *,
        challenger_optimizer: torch.optim.Optimizer | None = None,
        reference_optimizer: torch.optim.Optimizer | None = None,
        update_steps: int = 1,
        score_fn: ScoreFunction = gaussian_nll,
        loss_builder: LossBuilder | None = None,
        reference_builder: object | None = None,
        revealed_buffer: object | None = None,
    ) -> None:
        if update_steps < 0:
            raise ValueError("update_steps cannot be negative")
        if (challenger_optimizer is None) != (reference_optimizer is None):
            raise ValueError("q and r optimizers must be supplied together for equal budgets")
        if update_steps > 0 and challenger_optimizer is None:
            raise ValueError("positive update_steps require both q and r optimizers")

        self.states = states
        self.reveal_queue = reveal_queue
        self.evidence = evidence
        self.policy = policy
        self.challenger_optimizer = challenger_optimizer
        self.reference_optimizer = reference_optimizer
        self.update_steps = int(update_steps)
        self.score_fn = score_fn
        self.loss_builder = loss_builder
        self.reference_builder = reference_builder
        self.revealed_buffer = revealed_buffer
        self._validate_optimizer_ownership()

    def _validate_optimizer_ownership(self) -> None:
        deployed = _module_parameter_ids(self.states.deployed)
        challenger = _module_parameter_ids(self.states.challenger)
        reference = _module_parameter_ids(self.states.reference)
        q_optimized = _optimizer_parameter_ids(self.challenger_optimizer)
        r_optimized = _optimizer_parameter_ids(self.reference_optimizer)
        if q_optimized & deployed or r_optimized & deployed:
            raise ValueError("the deployed state p must never belong to an online optimizer")
        if not q_optimized.issubset(challenger):
            raise ValueError("challenger optimizer contains parameters outside q")
        if not r_optimized.issubset(reference):
            raise ValueError("reference optimizer contains parameters outside r")
        if q_optimized & r_optimized:
            raise ValueError("q and r optimizers must not share parameters")

    def _score(self, prediction: object, target: torch.Tensor) -> float:
        try:
            value = self.score_fn(prediction, target, reduction="mean")
        except TypeError:
            value = self.score_fn(prediction, target)
        value = torch.as_tensor(value).detach()
        if value.numel() != 1:
            value = value.mean()
        return float(value.item())

    def _score_reveals(self, revealed: RevealBatch) -> tuple[OriginScores, ...]:
        return tuple(
            OriginScores(
                origin=record.origin,
                horizon_index=record.horizon_index,
                score_p=self._score(record.pred_p, record.target),
                score_q=self._score(record.pred_q, record.target),
                score_r=self._score(record.pred_r, record.target),
            )
            for record in revealed
        )

    @staticmethod
    def _aggregate_differences(
        scores: tuple[OriginScores, ...],
    ) -> tuple[float | None, float | None]:
        if not scores:
            return None, None
        count = len(scores)
        d_f = sum(score.d_f for score in scores) / count
        d_v = sum(score.d_v for score in scores) / count
        return d_f, d_v

    def _default_loss(
        self,
        model: nn.Module,
        revealed: RevealBatch,
        role: Literal["challenger", "reference"],
    ) -> torch.Tensor:
        losses: list[torch.Tensor] = []
        for record in revealed:
            if role == "challenger":
                if record.history is None:
                    raise ValueError("queued history is required for default challenger updates")
                distribution = model.predict_dist(record.history, record.context)
            else:
                reference_context = (
                    record.context
                    if record.reference_context is None
                    else record.reference_context
                )
                distribution = model.predict_dist(None, reference_context)
            coordinate = _select_horizon(distribution, record.horizon_index)
            losses.append(gaussian_nll(coordinate, record.target, reduction="mean"))
        if not losses:
            raise ValueError("cannot build an update loss without reveals")
        return torch.stack(losses).mean()

    def _update_model(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        revealed: RevealBatch,
        role: Literal["challenger", "reference"],
    ) -> int:
        if not revealed or self.update_steps == 0:
            return 0
        was_training = model.training
        model.train()
        builder = self._default_loss if self.loss_builder is None else self.loss_builder
        completed = 0
        try:
            for _ in range(self.update_steps):
                optimizer.zero_grad(set_to_none=True)
                loss = builder(model, revealed, role)
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError("online update loss must be a finite scalar")
                loss.backward()
                optimizer.step()
                completed += 1
        finally:
            model.train(was_training)
        return completed

    def _append_revealed_buffer(
        self,
        timestamp: Hashable,
        target: torch.Tensor,
        revealed_context: torch.Tensor | None,
    ) -> None:
        if self.revealed_buffer is None:
            return
        if not hasattr(self.revealed_buffer, "append"):
            raise TypeError("revealed_buffer must expose append(timestamp, value, context)")
        value = torch.as_tensor(target).detach()
        if value.ndim >= 2:
            value = value.reshape(-1, value.shape[-1]).mean(dim=0)
        context = (
            torch.empty(0)
            if revealed_context is None
            else torch.as_tensor(revealed_context).detach()
        )
        if context.ndim >= 2:
            context = context.reshape(-1, context.shape[-1]).mean(dim=0)
        self.revealed_buffer.append(timestamp, value, context)

    def _update_pair(self, revealed: RevealBatch) -> tuple[int, int]:
        if self.challenger_optimizer is None or self.reference_optimizer is None:
            return 0, 0
        if not revealed or self.update_steps == 0:
            return 0, 0

        q_steps = self._update_model(
            self.states.challenger,
            self.challenger_optimizer,
            revealed,
            "challenger",
        )
        r_steps = self._update_model(
            self.states.reference,
            self.reference_optimizer,
            revealed,
            "reference",
        )
        if q_steps != r_steps:
            raise RuntimeError("q and r update budgets diverged")
        return q_steps, r_steps

    def _reference_context(self, context: torch.Tensor | None) -> torch.Tensor | None:
        if self.reference_builder is None:
            return context
        if context is None:
            raise ValueError("context-only reference builder requires known context")
        return self.reference_builder.build(
            context=context,
            revealed_buffer=self.revealed_buffer,
            current_history=None,
        )

    def issue(
        self,
        *,
        origin: Hashable,
        history: torch.Tensor,
        context: torch.Tensor | None,
        target_times: Iterable[Hashable] | torch.Tensor | None = None,
    ) -> ForecastTriplet:
        """Issue and enqueue an initial forecast before the first reveal."""

        history = _batched_history(history)
        context = _batched_context(context)
        reference_context = self._reference_context(context)
        self.states.eval()
        forecasts = self.states.predict(
            history,
            context,
            reference_context=reference_context,
        ).detach()
        times = None if target_times is None else tuple(
            target_times.detach().cpu().reshape(-1).tolist()
            if isinstance(target_times, torch.Tensor)
            else target_times
        )
        self.reveal_queue.push(
            origin=origin,
            pred_p=forecasts.p,
            pred_q=forecasts.q,
            pred_r=forecasts.r,
            target_times=times,
            history=history,
            context=context,
            reference_context=reference_context,
        )
        return forecasts

    def step(
        self,
        *,
        current_time: Hashable,
        target: torch.Tensor,
        history: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        origin: Hashable | None = None,
        target_times: Iterable[Hashable] | torch.Tensor | None = None,
        revealed_context: torch.Tensor | None = None,
        label_available: bool = True,
    ) -> OnlineStepResult:
        transaction = _StepTransaction(self)
        try:
            return self._step_impl(
                current_time=current_time,
                target=target,
                history=history,
                context=context,
                origin=origin,
                target_times=target_times,
                revealed_context=revealed_context,
                label_available=label_available,
                transaction=transaction,
            )
        except BaseException as error:
            try:
                transaction.rollback()
            except BaseException as rollback_error:
                raise RuntimeError(
                    "online step failed and its transaction could not be restored"
                ) from rollback_error
            raise

    def _step_impl(
        self,
        *,
        current_time: Hashable,
        target: torch.Tensor,
        history: torch.Tensor | None,
        context: torch.Tensor | None,
        origin: Hashable | None,
        target_times: Iterable[Hashable] | torch.Tensor | None,
        revealed_context: torch.Tensor | None,
        label_available: bool,
        transaction: _StepTransaction,
    ) -> OnlineStepResult:
        # 1-2: predictions remain immutable and models have not yet changed.
        revealed = self.reveal_queue.pop(current_time, target)
        origin_scores = self._score_reveals(revealed)

        # 3: evaluator-only truth may score a hidden label, but it must not
        # influence evidence, actions, online training, or the reference buffer.
        d_f, d_v = (
            self._aggregate_differences(origin_scores)
            if label_available
            else (None, None)
        )
        if d_f is not None and d_v is not None:
            summary = self.evidence.update(d_f=d_f, d_v=d_v, timestamp=current_time)
        else:
            summary = self.evidence.summary()

        # 4: revise copies the pre-update challenger snapshot into p.
        action = (
            HeartAction(self.policy.decide(summary))
            if label_available
            else HeartAction.MONITOR
        )
        if action is HeartAction.REVISE:
            transaction.capture_deployed()
            self.states.revise()

        # 5: q and r receive the same number of optimizer steps, after scoring.
        if label_available:
            if revealed and self.update_steps > 0:
                transaction.capture_updates()
            q_steps, r_steps = self._update_pair(revealed)
            self._append_revealed_buffer(current_time, target, revealed_context)
        else:
            q_steps, r_steps = 0, 0

        # 6-7: build the causal view, predict all states, then enqueue snapshots.
        forecasts: ForecastTriplet | None = None
        output: ActionOutput | None = None
        if history is not None:
            if context is None and self.reference_builder is not None:
                raise ValueError("context is required when issuing a new forecast")
            if origin is None:
                if target_times is not None:
                    materialized_times = tuple(
                        target_times.detach().cpu().reshape(-1).tolist()
                        if isinstance(target_times, torch.Tensor)
                        else target_times
                    )
                    if not materialized_times:
                        raise ValueError("target_times cannot be empty")
                    issue_origin = materialized_times[0]
                    target_times = materialized_times
                else:
                    try:
                        issue_origin = current_time + 1
                    except TypeError as exc:
                        raise ValueError(
                            "origin or target_times is required for non-additive timestamps"
                        ) from exc
            else:
                issue_origin = origin
            forecasts = self.issue(
                origin=issue_origin,
                history=history,
                context=context,
                target_times=target_times,
            )
            output = self.policy.select(action, forecasts)
        elif context is not None or target_times is not None:
            raise ValueError("history is required to issue a new forecast")

        return OnlineStepResult(
            timestamp=current_time,
            revealed=revealed,
            origin_scores=origin_scores,
            d_f=d_f,
            d_v=d_v,
            evidence=summary,
            action=action,
            update_steps_q=q_steps,
            update_steps_r=r_steps,
            forecasts=forecasts,
            output=output,
        )


OnlineUpdater = HEARTOnlineUpdater
