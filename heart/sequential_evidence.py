"""Clipped multi-window sequential evidence for HEART decisions."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence

import torch


class EvidenceConclusion(str, Enum):
    POSITIVE = "positive"
    BELOW_MARGIN = "below_margin"
    UNCERTAIN = "uncertain"
    CONFLICT = "conflict"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class ConfidenceInterval:
    mean: float
    lower: float
    upper: float


@dataclass(frozen=True)
class WindowEvidence:
    window: int
    samples: int
    forecastability: ConfidenceInterval
    validity: ConfidenceInterval


@dataclass(frozen=True)
class EvidenceSummary:
    count: int
    windows: tuple[WindowEvidence, ...]
    forecastability: EvidenceConclusion
    validity: EvidenceConclusion
    utility_margin_f: float
    utility_margin_v: float

    @property
    def forecastability_positive(self) -> bool:
        return self.forecastability is EvidenceConclusion.POSITIVE

    @property
    def forecastability_below_margin(self) -> bool:
        return self.forecastability is EvidenceConclusion.BELOW_MARGIN

    @property
    def validity_positive(self) -> bool:
        return self.validity is EvidenceConclusion.POSITIVE

    @property
    def validity_not_significant(self) -> bool:
        return self.validity is EvidenceConclusion.BELOW_MARGIN

    @property
    def conflicted(self) -> bool:
        return (
            self.forecastability is EvidenceConclusion.CONFLICT
            or self.validity is EvidenceConclusion.CONFLICT
        )

    @property
    def sufficient(self) -> bool:
        return self.forecastability is not EvidenceConclusion.INSUFFICIENT


def windows_from_lookback(
    lookback: int,
    relative: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
) -> tuple[int, ...]:
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    windows = tuple(sorted({max(1, int(round(lookback * ratio))) for ratio in relative}))
    if not windows or any(ratio <= 0 for ratio in relative):
        raise ValueError("relative windows must be positive")
    return windows


def calibrate_clip_bound(
    score_differences: torch.Tensor | Iterable[float],
    quantile: float = 0.995,
) -> float:
    """Calibrate B from validation differences; never call this on a test stream."""

    if not 0.0 < quantile <= 1.0:
        raise ValueError("quantile must be in (0, 1]")
    values = torch.as_tensor(list(score_differences) if not isinstance(score_differences, torch.Tensor) else score_differences)
    values = values.detach().float().reshape(-1)
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        raise ValueError("validation differences must contain finite values")
    bound = float(torch.quantile(values.abs(), quantile).item())
    if bound <= 0.0:
        raise ValueError("calibrated clip bound must be positive")
    return bound


class SequentialEvidence:
    """Maintain one clipped pair of score differences per real timestamp.

    Confidence intervals use a bounded Hoeffding supermartingale radius with
    alpha spending over every repeated look.  The spending schedule
    ``alpha / (t * (t + 1))`` sums to ``alpha`` over an unbounded stream, while
    Bonferroni protects both evidence streams and all configured windows.  This
    gives time-uniform control under the bounded conditional-mean null without
    requiring iid observations.

    The clipping bound and utility margins are constructor inputs so they can
    be frozen after validation.
    """

    def __init__(
        self,
        lookback: int,
        clip_bound: float,
        *,
        windows: Sequence[int] | None = None,
        alpha: float = 0.05,
        utility_margin_f: float = 0.0,
        utility_margin_v: float = 0.0,
        min_samples: int = 8,
        require_window_agreement: bool = True,
    ) -> None:
        if clip_bound <= 0 or not math.isfinite(clip_bound):
            raise ValueError("clip_bound must be finite and positive")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if min_samples <= 0:
            raise ValueError("min_samples must be positive")
        selected_windows = windows_from_lookback(lookback) if windows is None else tuple(
            sorted({int(window) for window in windows})
        )
        if not selected_windows or selected_windows[0] <= 0:
            raise ValueError("windows must contain positive integers")

        self.lookback = int(lookback)
        self.clip_bound = float(clip_bound)
        self.windows = selected_windows
        self.alpha = float(alpha)
        self.utility_margin_f = float(utility_margin_f)
        self.utility_margin_v = float(utility_margin_v)
        self.min_samples = int(min_samples)
        self.require_window_agreement = bool(require_window_agreement)
        self._d_f: deque[float] = deque(maxlen=max(self.windows))
        self._d_v: deque[float] = deque(maxlen=max(self.windows))
        self._count = 0
        self._last_timestamp: object | None = None

    def __len__(self) -> int:
        return self._count

    @staticmethod
    def _scalar(value: float | torch.Tensor, name: str) -> float:
        tensor = torch.as_tensor(value).detach()
        if tensor.numel() != 1:
            raise ValueError(
                f"{name} must be one aggregate scalar per true timestamp; "
                "average multiple forecast origins before update"
            )
        result = float(tensor.item())
        if not math.isfinite(result):
            raise ValueError(f"{name} must be finite")
        return result

    def update(
        self,
        d_f: float | torch.Tensor,
        d_v: float | torch.Tensor,
        *,
        timestamp: object | None = None,
    ) -> EvidenceSummary:
        if timestamp is not None:
            try:
                hash(timestamp)
            except TypeError as exc:
                raise TypeError("timestamp must be hashable") from exc
            if self._last_timestamp is not None:
                if timestamp == self._last_timestamp:
                    raise ValueError(
                        "evidence may be updated only once per true timestamp"
                    )
                try:
                    moves_forward = timestamp > self._last_timestamp
                except TypeError as exc:
                    raise TypeError("evidence timestamps must be strictly orderable") from exc
                if not moves_forward:
                    raise ValueError("evidence timestamps must be strictly increasing")
        value_f = self._scalar(d_f, "d_f")
        value_v = self._scalar(d_v, "d_v")
        bound = self.clip_bound
        self._d_f.append(min(bound, max(-bound, value_f)))
        self._d_v.append(min(bound, max(-bound, value_v)))
        self._count += 1
        if timestamp is not None:
            self._last_timestamp = timestamp
        return self.summary()

    def _interval(
        self,
        values: Sequence[float],
        *,
        look_index: int,
    ) -> ConfidenceInterval:
        n = len(values)
        mean = math.fsum(values) / n
        comparisons = max(1, 2 * len(self.windows))
        spending_denominator = look_index * (look_index + 1)
        radius = self.clip_bound * math.sqrt(
            2.0
            * math.log(
                2.0 * comparisons * spending_denominator / self.alpha
            )
            / n
        )
        return ConfidenceInterval(mean=mean, lower=mean - radius, upper=mean + radius)

    @staticmethod
    def _window_conclusion(
        interval: ConfidenceInterval, margin: float
    ) -> EvidenceConclusion:
        if interval.lower > margin:
            return EvidenceConclusion.POSITIVE
        if interval.upper <= margin:
            return EvidenceConclusion.BELOW_MARGIN
        return EvidenceConclusion.UNCERTAIN

    def _combine(
        self,
        conclusions: Sequence[EvidenceConclusion],
    ) -> EvidenceConclusion:
        if not conclusions:
            return EvidenceConclusion.INSUFFICIENT
        unique = set(conclusions)
        if unique == {EvidenceConclusion.POSITIVE}:
            return EvidenceConclusion.POSITIVE
        if unique == {EvidenceConclusion.BELOW_MARGIN}:
            return EvidenceConclusion.BELOW_MARGIN
        if (
            EvidenceConclusion.POSITIVE in unique
            and EvidenceConclusion.BELOW_MARGIN in unique
        ):
            return EvidenceConclusion.CONFLICT
        if not self.require_window_agreement:
            positive = sum(item is EvidenceConclusion.POSITIVE for item in conclusions)
            below = sum(item is EvidenceConclusion.BELOW_MARGIN for item in conclusions)
            if positive > len(conclusions) / 2:
                return EvidenceConclusion.POSITIVE
            if below > len(conclusions) / 2:
                return EvidenceConclusion.BELOW_MARGIN
        return EvidenceConclusion.UNCERTAIN

    def summary(self) -> EvidenceSummary:
        if self._count < self.min_samples:
            return EvidenceSummary(
                count=self._count,
                windows=(),
                forecastability=EvidenceConclusion.INSUFFICIENT,
                validity=EvidenceConclusion.INSUFFICIENT,
                utility_margin_f=self.utility_margin_f,
                utility_margin_v=self.utility_margin_v,
            )

        stored_f, stored_v = tuple(self._d_f), tuple(self._d_v)
        estimates: list[WindowEvidence] = []
        conclusions_f: list[EvidenceConclusion] = []
        conclusions_v: list[EvidenceConclusion] = []
        for window in self.windows:
            if len(stored_f) < window:
                continue
            samples = window
            interval_f = self._interval(
                stored_f[-samples:], look_index=self._count
            )
            interval_v = self._interval(
                stored_v[-samples:], look_index=self._count
            )
            estimates.append(
                WindowEvidence(
                    window=window,
                    samples=samples,
                    forecastability=interval_f,
                    validity=interval_v,
                )
            )
            conclusions_f.append(
                self._window_conclusion(interval_f, self.utility_margin_f)
            )
            conclusions_v.append(
                self._window_conclusion(interval_v, self.utility_margin_v)
            )
        if not estimates:
            return EvidenceSummary(
                count=self._count,
                windows=(),
                forecastability=EvidenceConclusion.INSUFFICIENT,
                validity=EvidenceConclusion.INSUFFICIENT,
                utility_margin_f=self.utility_margin_f,
                utility_margin_v=self.utility_margin_v,
            )
        return EvidenceSummary(
            count=self._count,
            windows=tuple(estimates),
            forecastability=self._combine(conclusions_f),
            validity=self._combine(conclusions_v),
            utility_margin_f=self.utility_margin_f,
            utility_margin_v=self.utility_margin_v,
        )

    @property
    def observations(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return tuple(self._d_f), tuple(self._d_v)

    def reset(self) -> None:
        self._d_f.clear()
        self._d_v.clear()
        self._count = 0
        self._last_timestamp = None


MultiWindowEvidence = SequentialEvidence
