"""Immutable prediction snapshots for delayed, coordinate-wise reveals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Hashable, Iterator, Mapping, Sequence

import torch


def _clone_tensor(value: torch.Tensor | None) -> torch.Tensor | None:
    return None if value is None else value.detach().clone()


def _snapshot_distribution(distribution: object, horizon_index: int | None = None) -> object:
    if not hasattr(distribution, "mean") or not hasattr(distribution, "scale"):
        raise TypeError("predictions must expose mean and scale tensors")
    mean = distribution.mean
    scale = distribution.scale
    if mean.ndim != 3 or mean.shape != scale.shape:
        raise ValueError("predictions must have matching [batch, horizon, channels] tensors")
    if horizon_index is not None:
        mean = mean[:, horizon_index : horizon_index + 1, :]
        scale = scale[:, horizon_index : horizon_index + 1, :]
    distribution_type = type(distribution)
    return distribution_type(mean=mean.detach().clone(), scale=scale.detach().clone())


def _copy_pending(record: "PendingForecast") -> "PendingForecast":
    return PendingForecast(
        origin=record.origin,
        target_time=record.target_time,
        horizon_index=record.horizon_index,
        pred_p=_snapshot_distribution(record.pred_p),
        pred_q=_snapshot_distribution(record.pred_q),
        pred_r=_snapshot_distribution(record.pred_r),
        history=_clone_tensor(record.history),
        context=_clone_tensor(record.context),
        reference_context=_clone_tensor(record.reference_context),
    )


def _target_for_prediction(target: torch.Tensor, prediction: object) -> torch.Tensor:
    value = torch.as_tensor(
        target,
        device=prediction.mean.device,
        dtype=prediction.mean.dtype,
    )
    batch, _, channels = prediction.mean.shape
    if value.ndim == 1:
        value = value.view(1, 1, -1)
    elif value.ndim == 2:
        value = value.unsqueeze(1)
    elif value.ndim != 3:
        raise ValueError("revealed target must have shape [C], [B,C], or [B,1,C]")
    if value.shape[1] != 1:
        raise ValueError("pop accepts one true timestamp at a time")
    try:
        value = torch.broadcast_to(value, (batch, 1, channels))
    except RuntimeError as exc:
        raise ValueError("revealed target does not match prediction shape") from exc
    return value.detach().clone()


@dataclass(frozen=True)
class PendingForecast:
    origin: Hashable
    target_time: Hashable
    horizon_index: int
    pred_p: object
    pred_q: object
    pred_r: object
    history: torch.Tensor | None = None
    context: torch.Tensor | None = None
    reference_context: torch.Tensor | None = None

    @property
    def p(self) -> object:
        return self.pred_p

    @property
    def q(self) -> object:
        return self.pred_q

    @property
    def r(self) -> object:
        return self.pred_r


@dataclass(frozen=True)
class RevealedForecast:
    origin: Hashable
    target_time: Hashable
    horizon_index: int
    pred_p: object
    pred_q: object
    pred_r: object
    target: torch.Tensor
    history: torch.Tensor | None = None
    context: torch.Tensor | None = None
    reference_context: torch.Tensor | None = None

    @property
    def p(self) -> object:
        return self.pred_p

    @property
    def q(self) -> object:
        return self.pred_q

    @property
    def r(self) -> object:
        return self.pred_r


@dataclass(frozen=True)
class RevealBatch(Sequence[RevealedForecast]):
    timestamp: Hashable
    records: tuple[RevealedForecast, ...]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int | slice) -> RevealedForecast | tuple[RevealedForecast, ...]:
        return self.records[index]

    def __iter__(self) -> Iterator[RevealedForecast]:
        return iter(self.records)

    @property
    def pred_p(self) -> tuple[object, ...]:
        return tuple(record.pred_p for record in self.records)

    @property
    def pred_q(self) -> tuple[object, ...]:
        return tuple(record.pred_q for record in self.records)

    @property
    def pred_r(self) -> tuple[object, ...]:
        return tuple(record.pred_r for record in self.records)

    @property
    def targets(self) -> tuple[torch.Tensor, ...]:
        return tuple(record.target for record in self.records)


@dataclass(frozen=True)
class _RevealQueueSnapshot:
    pending: tuple[tuple[Hashable, tuple[PendingForecast, ...]], ...]
    last_popped: Hashable | None
    size: int


class DelayedRevealQueue:
    """Queue detached p/q/r snapshots by their true target timestamp."""

    def __init__(
        self,
        target_provider: Callable[[Hashable], torch.Tensor] | Mapping[Hashable, torch.Tensor] | None = None,
    ) -> None:
        self._pending: dict[Hashable, list[PendingForecast]] = defaultdict(list)
        self._target_provider = target_provider
        self._last_popped: Hashable | None = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def pending_times(self) -> tuple[Hashable, ...]:
        try:
            return tuple(sorted(self._pending))
        except TypeError:
            return tuple(self._pending)

    def transaction_snapshot(self) -> _RevealQueueSnapshot:
        """Capture queue structure without copying immutable forecast tensors."""

        return _RevealQueueSnapshot(
            pending=tuple(
                (timestamp, tuple(records))
                for timestamp, records in self._pending.items()
            ),
            last_popped=self._last_popped,
            size=self._size,
        )

    def restore_transaction_snapshot(self, snapshot: _RevealQueueSnapshot) -> None:
        if not isinstance(snapshot, _RevealQueueSnapshot):
            raise TypeError("snapshot was not created by this reveal queue implementation")
        actual_size = sum(len(records) for _, records in snapshot.pending)
        if actual_size != snapshot.size or snapshot.size < 0:
            raise ValueError("reveal queue snapshot is inconsistent")
        restored: dict[Hashable, list[PendingForecast]] = defaultdict(list)
        for timestamp, records in snapshot.pending:
            restored[timestamp].extend(records)
        self._pending = restored
        self._last_popped = snapshot.last_popped
        self._size = snapshot.size

    def _default_target_times(self, origin: Hashable, horizon: int) -> tuple[Hashable, ...]:
        try:
            return tuple(origin + offset for offset in range(horizon))
        except TypeError as exc:
            raise ValueError("target_times are required for non-additive origins") from exc

    def push(
        self,
        *,
        origin: Hashable,
        pred_p: object,
        pred_q: object,
        pred_r: object,
        target_times: Sequence[Hashable] | torch.Tensor | None = None,
        history: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        reference_context: torch.Tensor | None = None,
    ) -> None:
        shapes = [prediction.mean.shape for prediction in (pred_p, pred_q, pred_r)]
        if len(set(shapes)) != 1 or len(shapes[0]) != 3:
            raise ValueError("p/q/r predictions must have one identical [B,H,C] shape")
        horizon = shapes[0][1]
        if target_times is None:
            times = self._default_target_times(origin, horizon)
        elif isinstance(target_times, torch.Tensor):
            times = tuple(target_times.detach().cpu().reshape(-1).tolist())
        else:
            times = tuple(target_times)
        if len(times) != horizon:
            raise ValueError("target_times length must equal forecast horizon")
        if len(set(times)) != len(times):
            raise ValueError("target_times within one forecast must be unique")

        history_snapshot = _clone_tensor(history)
        context_snapshot = _clone_tensor(context)
        reference_snapshot = _clone_tensor(reference_context)
        records: list[PendingForecast] = []
        for index, target_time in enumerate(times):
            if self._last_popped is not None:
                try:
                    stale = target_time <= self._last_popped
                except TypeError as exc:
                    raise TypeError(
                        "target timestamps must be orderable with reveal timestamps"
                    ) from exc
                if stale:
                    raise ValueError("cannot enqueue a target timestamp that was already revealed")
            records.append(
                PendingForecast(
                    origin=origin,
                    target_time=target_time,
                    horizon_index=index,
                    pred_p=_snapshot_distribution(pred_p, index),
                    pred_q=_snapshot_distribution(pred_q, index),
                    pred_r=_snapshot_distribution(pred_r, index),
                    history=history_snapshot,
                    context=context_snapshot,
                    reference_context=reference_snapshot,
                )
            )
        for record in records:
            self._pending[record.target_time].append(record)
        self._size += len(records)

    def _resolve_target(self, timestamp: Hashable, target: torch.Tensor | None) -> torch.Tensor:
        if target is not None:
            return target
        provider = self._target_provider
        if provider is None:
            raise ValueError("a revealed target or target_provider is required")
        return provider[timestamp] if isinstance(provider, Mapping) else provider(timestamp)

    def pop(
        self,
        current_time: Hashable,
        target: torch.Tensor | None = None,
    ) -> RevealBatch:
        if self._last_popped is not None:
            try:
                moves_forward = current_time > self._last_popped
            except TypeError as exc:
                raise TypeError("reveal timestamps must be strictly orderable") from exc
            if not moves_forward:
                raise ValueError("reveal timestamps must be strictly increasing")

        for pending_time in self._pending:
            try:
                is_overdue = pending_time < current_time
            except TypeError as exc:
                raise TypeError(
                    "pending and reveal timestamps must be strictly orderable"
                ) from exc
            if is_overdue:
                raise ValueError(
                    f"cannot skip pending target timestamp {pending_time!r}; "
                    "reveal pending timestamps in chronological order"
                )

        # Do not mutate queue state until target lookup, shape validation, and
        # snapshot construction all succeed.  This makes a failed reveal safe
        # to retry with the correct target.
        pending = self._pending.get(current_time, [])
        if not pending:
            self._last_popped = current_time
            return RevealBatch(timestamp=current_time, records=())
        truth = self._resolve_target(current_time, target)
        records = tuple(
            RevealedForecast(
                origin=record.origin,
                target_time=record.target_time,
                horizon_index=record.horizon_index,
                pred_p=_snapshot_distribution(record.pred_p),
                pred_q=_snapshot_distribution(record.pred_q),
                pred_r=_snapshot_distribution(record.pred_r),
                target=_target_for_prediction(truth, record.pred_p),
                history=_clone_tensor(record.history),
                context=_clone_tensor(record.context),
                reference_context=_clone_tensor(record.reference_context),
            )
            for record in pending
        )
        del self._pending[current_time]
        self._size -= len(records)
        self._last_popped = current_time
        return RevealBatch(timestamp=current_time, records=records)

    def peek(self, timestamp: Hashable) -> tuple[PendingForecast, ...]:
        return tuple(_copy_pending(record) for record in self._pending.get(timestamp, ()))


RevealQueue = DelayedRevealQueue
