"""Multivariate Switch-VAR generator with persistent exogenous context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch

from .regimes import (
    Regime,
    RegimeLike,
    SyntheticStream,
    _validate_strength,
    normalize_regime,
)
from .switch_ar import _generator_for


def _stable_matrix(matrix: torch.Tensor, maximum_radius: float) -> torch.Tensor:
    if not 0 < maximum_radius < 1:
        raise ValueError("maximum_radius must lie in (0, 1)")
    radius = torch.linalg.eigvals(matrix).abs().max().real
    if bool(radius > maximum_radius):
        matrix = matrix * (maximum_radius / radius)
    return matrix


def _stationary_covariance(
    transition: torch.Tensor,
    driving_covariance: torch.Tensor,
    iterations: int = 256,
) -> torch.Tensor:
    """Solve ``P = A P A' + Q`` by stable fixed-point iteration."""

    covariance = driving_covariance.clone()
    for _ in range(iterations):
        covariance = transition @ covariance @ transition.transpose(-1, -2) + driving_covariance
    return 0.5 * (covariance + covariance.transpose(-1, -2))


def _safe_cholesky(covariance: torch.Tensor) -> torch.Tensor:
    identity = torch.eye(
        covariance.shape[-1], device=covariance.device, dtype=covariance.dtype
    )
    jitter = 1e-7 if covariance.dtype == torch.float32 else 1e-10
    return torch.linalg.cholesky(covariance + jitter * identity)


@dataclass(frozen=True)
class VARRegimeSchedule:
    transition: torch.Tensor
    innovation_cholesky: torch.Tensor
    phase: torch.Tensor
    regime: Regime


class SwitchVAR:
    """Generate ``Y_t = A_t Y_(t-1) + B Z_t + epsilon_t`` streams.

    The default pair of transition matrices changes both signs and cross-channel
    dependencies while remaining stable. The context matrix is held fixed in
    every regime so exogenous information remains useful when history fails.
    """

    def __init__(
        self,
        n_channels: int,
        context_dim: int = 1,
        length: Optional[int] = None,
        *,
        transition: Optional[torch.Tensor] = None,
        shifted_transition: Optional[torch.Tensor] = None,
        context_matrix: Optional[torch.Tensor] = None,
        innovation_scale: float = 0.3,
        maximum_radius: float = 0.8,
        burn_in: int = 64,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if n_channels < 1:
            raise ValueError("n_channels must be positive")
        if context_dim < 0:
            raise ValueError("context_dim cannot be negative")
        if length is not None and length < 1:
            raise ValueError("length must be positive")
        if innovation_scale <= 0:
            raise ValueError("innovation_scale must be positive")
        if burn_in < 0:
            raise ValueError("burn_in cannot be negative")

        self.n_channels = int(n_channels)
        self.context_dim = int(context_dim)
        self.length = None if length is None else int(length)
        self.innovation_scale = float(innovation_scale)
        self.maximum_radius = float(maximum_radius)
        self.burn_in = int(burn_in)
        self.device = torch.device("cpu" if device is None else device)
        self.dtype = dtype

        self.base_transition = self._prepare_transition(transition, shifted=False)
        self.shifted_transition = self._prepare_transition(
            shifted_transition, shifted=True
        )
        self.context_matrix = self._prepare_context_matrix(context_matrix)

    def _prepare_transition(
        self, value: Optional[torch.Tensor], *, shifted: bool
    ) -> torch.Tensor:
        if value is None:
            identity = torch.eye(
                self.n_channels, device=self.device, dtype=self.dtype
            )
            if self.n_channels == 1:
                matrix = (-0.8 if shifted else 0.8) * identity
            else:
                coupling = torch.roll(identity, shifts=1 if shifted else -1, dims=1)
                diagonal = -0.45 if shifted else 0.55
                matrix = diagonal * identity + 0.22 * coupling
        else:
            matrix = torch.as_tensor(value, device=self.device, dtype=self.dtype)
            if matrix.shape != (self.n_channels, self.n_channels):
                raise ValueError("transition matrices must have shape [channels, channels]")
        return _stable_matrix(matrix.clone(), self.maximum_radius)

    def _prepare_context_matrix(self, value: Optional[torch.Tensor]) -> torch.Tensor:
        expected = (self.n_channels, self.context_dim)
        if value is not None:
            matrix = torch.as_tensor(value, device=self.device, dtype=self.dtype)
            if matrix.shape != expected:
                raise ValueError(
                    "context_matrix must have shape [n_channels, context_dim]"
                )
            return matrix.clone()
        if self.context_dim == 0:
            return torch.empty(expected, device=self.device, dtype=self.dtype)
        channel_ids = torch.arange(
            1, self.n_channels + 1, device=self.device, dtype=self.dtype
        ).unsqueeze(1)
        context_ids = torch.arange(
            1, self.context_dim + 1, device=self.device, dtype=self.dtype
        ).unsqueeze(0)
        return 0.2 * torch.sin(channel_ids * context_ids)

    def _matched_history_free_covariance(self) -> torch.Tensor:
        identity = torch.eye(
            self.n_channels, device=self.device, dtype=self.dtype
        )
        innovation_covariance = self.innovation_scale**2 * identity
        context_covariance = self.context_matrix @ self.context_matrix.transpose(-1, -2)
        stationary = _stationary_covariance(
            self.base_transition, innovation_covariance + context_covariance
        )
        residual = stationary - context_covariance
        eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (residual + residual.T))
        eigenvalues = eigenvalues.clamp_min(torch.finfo(self.dtype).eps)
        return (eigenvectors * eigenvalues.unsqueeze(0)) @ eigenvectors.T

    def _matched_innovation_covariance(
        self, transition: torch.Tensor
    ) -> torch.Tensor:
        identity = torch.eye(
            self.n_channels, device=self.device, dtype=self.dtype
        )
        base_innovation = self.innovation_scale**2 * identity
        context_covariance = self.context_matrix @ self.context_matrix.transpose(-1, -2)
        stationary = _stationary_covariance(
            self.base_transition, base_innovation + context_covariance
        )
        residual = (
            stationary
            - transition @ stationary @ transition.transpose(-1, -2)
            - context_covariance
        )
        residual = 0.5 * (residual + residual.transpose(-1, -2))
        eigenvalues, eigenvectors = torch.linalg.eigh(residual)
        eigenvalues = eigenvalues.clamp_min(torch.finfo(self.dtype).eps)
        return (eigenvectors * eigenvalues.unsqueeze(0)) @ eigenvectors.T

    def build_schedule(
        self,
        length: int,
        regime: RegimeLike,
        *,
        shift_time: Optional[int] = None,
        recovery_time: Optional[int] = None,
        burst_duration: Optional[int] = None,
        burst_multiplier: float = 4.0,
        strength: float = 1.0,
    ) -> VARRegimeSchedule:
        if length < 1:
            raise ValueError("length must be positive")
        if burst_multiplier < 1:
            raise ValueError("burst_multiplier must be at least one")
        strength = _validate_strength(strength)
        regime = normalize_regime(regime)
        base_cholesky = self.innovation_scale * torch.eye(
            self.n_channels, device=self.device, dtype=self.dtype
        )
        transition = self.base_transition.expand(length, -1, -1).clone()
        cholesky = base_cholesky.expand(length, -1, -1).clone()
        phase = torch.zeros(length, device=self.device, dtype=torch.long)

        def boundary(value: Optional[int], default: int, name: str) -> int:
            result = default if value is None else int(value)
            if result < 0 or result > length:
                raise ValueError(f"{name} must lie in [0, length]")
            return result

        if regime is Regime.REVISE:
            start = boundary(shift_time, length // 2, "shift_time")
            shifted = self.base_transition + strength * (
                self.shifted_transition - self.base_transition
            )
            transition[start:] = _stable_matrix(shifted, self.maximum_radius)
            phase[start:] = 1
        elif regime is Regime.ABSTAIN:
            start = 0 if shift_time is None else boundary(
                shift_time, length // 2, "shift_time"
            )
            weakened = (1.0 - strength) * self.base_transition
            transition[start:] = weakened
            matched = _safe_cholesky(
                self._matched_innovation_covariance(weakened)
            )
            cholesky[start:] = matched
            phase[start:] = 2
        elif regime is Regime.TRANSIENT:
            start = boundary(shift_time, length // 2, "shift_time")
            duration = max(1, length // 10) if burst_duration is None else int(burst_duration)
            if duration < 1:
                raise ValueError("burst_duration must be positive")
            stop = min(length, start + duration)
            effective_multiplier = 1.0 + strength * (float(burst_multiplier) - 1.0)
            cholesky[start:stop] *= effective_multiplier
            phase[start:stop] = 3
        elif regime is Regime.RECURRING:
            start = boundary(shift_time, length // 3, "shift_time")
            recovery = boundary(recovery_time, (2 * length) // 3, "recovery_time")
            if recovery <= start:
                raise ValueError("recovery_time must be later than shift_time")
            shifted = self.base_transition + strength * (
                self.shifted_transition - self.base_transition
            )
            transition[start:recovery] = _stable_matrix(
                shifted, self.maximum_radius
            )
            phase[start:recovery] = 1

        return VARRegimeSchedule(transition, cholesky, phase, regime)

    def generate(
        self,
        length: Optional[int] = None,
        *,
        regime: RegimeLike = Regime.TRUST,
        n_streams: int = 1,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        context: Optional[torch.Tensor] = None,
        initial_value: Optional[torch.Tensor] = None,
        shift_time: Optional[int] = None,
        recovery_time: Optional[int] = None,
        burst_duration: Optional[int] = None,
        burst_multiplier: float = 4.0,
        strength: float = 1.0,
    ) -> SyntheticStream:
        stream_length = self.length if length is None else int(length)
        if stream_length is None or stream_length < 1:
            raise ValueError("length must be supplied at construction or generation")
        if isinstance(n_streams, bool) or int(n_streams) != n_streams or n_streams < 1:
            raise ValueError("n_streams must be a positive integer")
        n_streams = int(n_streams)
        random = _generator_for(self.device, seed, generator)
        schedule = self.build_schedule(
            stream_length,
            regime,
            shift_time=shift_time,
            recovery_time=recovery_time,
            burst_duration=burst_duration,
            burst_multiplier=burst_multiplier,
            strength=strength,
        )

        if context is None:
            context_values = torch.randn(
                n_streams,
                stream_length,
                self.context_dim,
                device=self.device,
                dtype=self.dtype,
                generator=random,
            )
        else:
            context_values = torch.as_tensor(context, device=self.device, dtype=self.dtype)
            expected = (n_streams, stream_length, self.context_dim)
            if context_values.shape != expected:
                raise ValueError(f"context must have shape {expected}")

        initial_driving_covariance = (
            schedule.innovation_cholesky[0]
            @ schedule.innovation_cholesky[0].transpose(-1, -2)
            + self.context_matrix @ self.context_matrix.transpose(-1, -2)
        )
        initial_covariance = _stationary_covariance(
            schedule.transition[0], initial_driving_covariance
        )
        if initial_value is None:
            previous = torch.randn(
                n_streams,
                self.n_channels,
                device=self.device,
                dtype=self.dtype,
                generator=random,
            ) @ _safe_cholesky(initial_covariance).T
        else:
            previous = torch.as_tensor(initial_value, device=self.device, dtype=self.dtype)
            try:
                previous = torch.broadcast_to(
                    previous, (n_streams, self.n_channels)
                ).clone()
            except RuntimeError as exc:
                raise ValueError(
                    "initial_value must broadcast to [n_streams, n_channels]"
                ) from exc

        for _ in range(self.burn_in):
            z = torch.randn(
                n_streams,
                self.context_dim,
                device=self.device,
                dtype=self.dtype,
                generator=random,
            )
            epsilon = torch.randn(
                n_streams,
                self.n_channels,
                device=self.device,
                dtype=self.dtype,
                generator=random,
            ) @ schedule.innovation_cholesky[0].T
            previous = (
                previous @ schedule.transition[0].T
                + z @ self.context_matrix.T
                + epsilon
            )

        standard_noise = torch.randn(
            n_streams,
            stream_length,
            self.n_channels,
            device=self.device,
            dtype=self.dtype,
            generator=random,
        )
        target = torch.empty_like(standard_noise)
        for time_index in range(stream_length):
            epsilon = standard_noise[:, time_index] @ schedule.innovation_cholesky[
                time_index
            ].T
            current = (
                previous @ schedule.transition[time_index].T
                + context_values[:, time_index] @ self.context_matrix.T
                + epsilon
            )
            target[:, time_index] = current
            previous = current

        return SyntheticStream(
            target=target,
            context=None if self.context_dim == 0 else context_values,
            regime=schedule.phase,
            parameters={
                "transition": schedule.transition,
                "context_matrix": self.context_matrix,
                "innovation_cholesky": schedule.innovation_cholesky,
                "strength": torch.tensor(
                    float(strength), device=self.device, dtype=self.dtype
                ),
            },
            name=f"switch_var/{schedule.regime.value}",
        )

    def sample(self, *args, **kwargs) -> torch.Tensor:
        return self.generate(*args, **kwargs).target

    __call__ = generate


def generate_switch_var(
    length: int,
    *,
    n_channels: int,
    context_dim: int = 1,
    regime: RegimeLike = Regime.TRUST,
    n_streams: int = 1,
    seed: Optional[int] = None,
    **kwargs,
) -> SyntheticStream:
    """Functional wrapper around :class:`SwitchVAR`."""

    generate_keys = {
        "generator",
        "context",
        "initial_value",
        "shift_time",
        "recovery_time",
        "burst_duration",
        "burst_multiplier",
        "strength",
    }
    generation = {key: kwargs.pop(key) for key in list(kwargs) if key in generate_keys}
    return SwitchVAR(
        n_channels=n_channels,
        context_dim=context_dim,
        length=length,
        **kwargs,
    ).generate(regime=regime, n_streams=n_streams, seed=seed, **generation)


__all__ = ["SwitchVAR", "VARRegimeSchedule", "generate_switch_var"]
