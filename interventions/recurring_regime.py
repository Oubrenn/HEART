"""A -> B -> A recurring-regime intervention."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from ._common import canonical_series, interval
from .regime_shift import regime_shift


def recurring_regime(
    series: torch.Tensor,
    start: int,
    *,
    duration: Optional[int] = None,
    recovery_time: Optional[int] = None,
    strength: float = 0.5,
    offset: Union[float, torch.Tensor] = 0.0,
    mixing: Optional[torch.Tensor] = None,
    channels: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
) -> torch.Tensor:
    """Apply regime B on ``[start, recovery_time)`` and restore A exactly."""

    values, _ = canonical_series(series)
    if duration is not None and recovery_time is not None:
        raise ValueError("Pass either duration or recovery_time, not both")
    if duration is None and recovery_time is None:
        remaining = values.shape[1] - int(start)
        if remaining < 2:
            raise ValueError("a recurring regime requires time for a recovered A segment")
        recovery_time = int(start) + max(1, remaining // 2)
    _, recovery = interval(
        values.shape[1], start, duration=duration, end=recovery_time
    )
    if recovery >= values.shape[1]:
        raise ValueError("recovery must occur before the end of the series")
    return regime_shift(
        series,
        start,
        end=recovery,
        strength=strength,
        offset=offset,
        mixing=mixing,
        channels=channels,
    )


apply_recurring_regime = recurring_regime
inject_recurring_regime = recurring_regime


__all__ = [
    "apply_recurring_regime",
    "inject_recurring_regime",
    "recurring_regime",
]
