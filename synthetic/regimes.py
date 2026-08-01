"""Regime schedules and shared containers for controlled synthetic streams."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Mapping, Optional, Union

import torch


class Regime(str, Enum):
    """Controlled mechanisms used by the HEART diagnostic experiments."""

    TRUST = "trust"
    REVISE = "revise"
    ABSTAIN = "abstain"
    TRANSIENT = "transient"
    RECURRING = "recurring"


RegimeLike = Union[str, Regime]


_REGIME_ALIASES = {
    "stable": Regime.TRUST,
    "shift": Regime.REVISE,
    "widen": Regime.ABSTAIN,
    "burst": Regime.TRANSIENT,
    "a-b-a": Regime.RECURRING,
    "aba": Regime.RECURRING,
}


def normalize_regime(regime: RegimeLike) -> Regime:
    """Return a canonical :class:`Regime` from a string or enum value."""

    if isinstance(regime, Regime):
        return regime
    key = str(regime).strip().lower().replace("_", "-")
    if key in _REGIME_ALIASES:
        return _REGIME_ALIASES[key]
    try:
        return Regime(key)
    except ValueError as exc:
        choices = ", ".join(item.value for item in Regime)
        raise ValueError(f"Unknown regime {regime!r}; expected one of: {choices}") from exc


@dataclass(frozen=True)
class SyntheticStream:
    """A batch of generated streams and the mechanism that produced them.

    ``target`` has shape ``[streams, time, channels]``. ``context`` is either
    ``None`` or ``[streams, time, context_features]``. Mechanism parameters are
    shared across streams and indexed by time where appropriate.
    """

    target: torch.Tensor
    context: Optional[torch.Tensor]
    regime: torch.Tensor
    parameters: Mapping[str, torch.Tensor]
    name: str

    def __post_init__(self) -> None:
        if self.target.ndim != 3:
            raise ValueError("target must have shape [streams, time, channels]")
        if self.context is not None:
            if self.context.ndim != 3:
                raise ValueError("context must have shape [streams, time, features]")
            if self.context.shape[:2] != self.target.shape[:2]:
                raise ValueError("context and target must share stream/time dimensions")
        if self.regime.ndim != 1 or self.regime.shape[0] != self.target.shape[1]:
            raise ValueError("regime must be a length-time vector")

    @property
    def values(self) -> torch.Tensor:
        """Alias for code that treats a generated stream as observed values."""

        return self.target

    def detach(self) -> "SyntheticStream":
        return SyntheticStream(
            target=self.target.detach(),
            context=None if self.context is None else self.context.detach(),
            regime=self.regime.detach(),
            parameters={key: value.detach() for key, value in self.parameters.items()},
            name=self.name,
        )

    def to(self, *args, **kwargs) -> "SyntheticStream":
        target = self.target.to(*args, **kwargs)
        return SyntheticStream(
            target=target,
            context=None if self.context is None else self.context.to(*args, **kwargs),
            regime=self.regime.to(device=target.device),
            parameters={key: value.to(*args, **kwargs) for key, value in self.parameters.items()},
            name=self.name,
        )


@dataclass(frozen=True)
class ARRegimeSchedule:
    """Time-indexed coefficients for a Switch-AR stream."""

    coefficient: torch.Tensor
    intercept: torch.Tensor
    innovation_scale: torch.Tensor
    phase: torch.Tensor
    regime: Regime


def _validate_length(length: int) -> int:
    if isinstance(length, bool) or int(length) != length or length < 1:
        raise ValueError("length must be a positive integer")
    return int(length)


def _validate_boundary(value: Optional[int], length: int, default: int, name: str) -> int:
    boundary = default if value is None else int(value)
    if boundary < 0 or boundary > length:
        raise ValueError(f"{name} must lie in [0, length]")
    return boundary


def _validate_strength(strength: float) -> float:
    result = float(strength)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("strength must lie in [0, 1]")
    return result


def build_ar_regime(
    length: int,
    regime: RegimeLike = Regime.TRUST,
    *,
    base_coefficient: float = 0.8,
    intercept: float = 0.0,
    noise_scale: float = 0.6,
    shift_time: Optional[int] = None,
    recovery_time: Optional[int] = None,
    burst_duration: Optional[int] = None,
    burst_multiplier: float = 4.0,
    strength: float = 1.0,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
) -> ARRegimeSchedule:
    """Build one of the five controlled Switch-AR mechanisms.

    The abstain mechanism sets ``a=0`` and increases the innovation standard
    deviation so its stationary marginal variance equals that of the stable
    ``a=base_coefficient`` process. If ``shift_time`` is explicitly supplied,
    abstention begins at that boundary; otherwise it applies to the full stream.
    """

    length = _validate_length(length)
    regime = normalize_regime(regime)
    coefficient_value = float(base_coefficient)
    if not -1.0 < coefficient_value < 1.0:
        raise ValueError("base_coefficient must be strictly inside (-1, 1)")
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    if burst_multiplier < 1:
        raise ValueError("burst_multiplier must be at least one")
    strength = _validate_strength(strength)

    target_device = torch.device("cpu" if device is None else device)
    coefficient = torch.full((length,), coefficient_value, device=target_device, dtype=dtype)
    intercept_track = torch.full((length,), float(intercept), device=target_device, dtype=dtype)
    innovation = torch.full((length,), float(noise_scale), device=target_device, dtype=dtype)
    phase = torch.zeros(length, device=target_device, dtype=torch.long)

    if regime is Regime.REVISE:
        start = _validate_boundary(shift_time, length, length // 2, "shift_time")
        coefficient[start:] = coefficient_value * (1.0 - 2.0 * strength)
        phase[start:] = 1
    elif regime is Regime.ABSTAIN:
        start = 0 if shift_time is None else _validate_boundary(
            shift_time, length, length // 2, "shift_time"
        )
        weakened_coefficient = coefficient_value * (1.0 - strength)
        stationary_variance = float(noise_scale) ** 2 / (1.0 - coefficient_value**2)
        matched_scale = (
            stationary_variance * (1.0 - weakened_coefficient**2)
        ) ** 0.5
        coefficient[start:] = weakened_coefficient
        innovation[start:] = matched_scale
        phase[start:] = 2
    elif regime is Regime.TRANSIENT:
        start = _validate_boundary(shift_time, length, length // 2, "shift_time")
        duration = max(1, length // 10) if burst_duration is None else int(burst_duration)
        if duration < 1:
            raise ValueError("burst_duration must be positive")
        stop = min(length, start + duration)
        effective_multiplier = 1.0 + strength * (float(burst_multiplier) - 1.0)
        innovation[start:stop] *= effective_multiplier
        phase[start:stop] = 3
    elif regime is Regime.RECURRING:
        start = _validate_boundary(shift_time, length, length // 3, "shift_time")
        recovery = _validate_boundary(
            recovery_time, length, (2 * length) // 3, "recovery_time"
        )
        if recovery <= start:
            raise ValueError("recovery_time must be later than shift_time")
        coefficient[start:recovery] = coefficient_value * (1.0 - 2.0 * strength)
        phase[start:recovery] = 1

    return ARRegimeSchedule(
        coefficient=coefficient,
        intercept=intercept_track,
        innovation_scale=innovation,
        phase=phase,
        regime=regime,
    )


make_ar_schedule = build_ar_regime


__all__ = [
    "ARRegimeSchedule",
    "Regime",
    "RegimeLike",
    "SyntheticStream",
    "build_ar_regime",
    "make_ar_schedule",
    "normalize_regime",
]
