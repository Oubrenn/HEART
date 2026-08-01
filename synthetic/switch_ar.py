"""Univariate controlled Switch-AR stream generator."""

from __future__ import annotations

from typing import Optional, Union

import torch

from .regimes import Regime, RegimeLike, SyntheticStream, build_ar_regime


def _generator_for(
    device: torch.device,
    seed: Optional[int],
    generator: Optional[torch.Generator],
) -> Optional[torch.Generator]:
    if seed is not None and generator is not None:
        raise ValueError("Pass either seed or generator, not both")
    if generator is not None:
        return generator
    if seed is None:
        return None
    result = torch.Generator(device=device)
    result.manual_seed(int(seed))
    return result


class SwitchAR:
    """Generate batches from ``Y_t = mu_t + a_t Y_(t-1) + sigma_t eps_t``."""

    def __init__(
        self,
        length: Optional[int] = None,
        *,
        coefficient: float = 0.8,
        intercept: float = 0.0,
        noise_scale: float = 0.6,
        burn_in: int = 64,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if length is not None and length < 1:
            raise ValueError("length must be positive")
        if burn_in < 0:
            raise ValueError("burn_in cannot be negative")
        self.length = None if length is None else int(length)
        self.coefficient = float(coefficient)
        self.intercept = float(intercept)
        self.noise_scale = float(noise_scale)
        self.burn_in = int(burn_in)
        self.device = torch.device("cpu" if device is None else device)
        self.dtype = dtype

    def generate(
        self,
        length: Optional[int] = None,
        *,
        regime: RegimeLike = Regime.TRUST,
        n_streams: int = 1,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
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

        schedule = build_ar_regime(
            stream_length,
            regime,
            base_coefficient=self.coefficient,
            intercept=self.intercept,
            noise_scale=self.noise_scale,
            shift_time=shift_time,
            recovery_time=recovery_time,
            burst_duration=burst_duration,
            burst_multiplier=burst_multiplier,
            strength=strength,
            device=self.device,
            dtype=self.dtype,
        )
        random = _generator_for(self.device, seed, generator)

        if initial_value is None:
            initial_mean = schedule.intercept[0] / (1.0 - schedule.coefficient[0])
            initial_std = schedule.innovation_scale[0] / torch.sqrt(
                1.0 - schedule.coefficient[0].square()
            )
            previous = initial_mean + initial_std * torch.randn(
                n_streams, 1, device=self.device, dtype=self.dtype, generator=random
            )
        else:
            previous = torch.as_tensor(initial_value, device=self.device, dtype=self.dtype)
            try:
                previous = torch.broadcast_to(previous, (n_streams, 1)).clone()
            except RuntimeError as exc:
                raise ValueError("initial_value must broadcast to [n_streams, 1]") from exc

        for _ in range(self.burn_in):
            innovation = torch.randn(
                n_streams, 1, device=self.device, dtype=self.dtype, generator=random
            )
            previous = (
                schedule.intercept[0]
                + schedule.coefficient[0] * previous
                + schedule.innovation_scale[0] * innovation
            )

        noise = torch.randn(
            n_streams,
            stream_length,
            1,
            device=self.device,
            dtype=self.dtype,
            generator=random,
        )
        target = torch.empty_like(noise)
        for time_index in range(stream_length):
            current = (
                schedule.intercept[time_index]
                + schedule.coefficient[time_index] * previous
                + schedule.innovation_scale[time_index] * noise[:, time_index]
            )
            target[:, time_index] = current
            previous = current

        return SyntheticStream(
            target=target,
            context=None,
            regime=schedule.phase,
            parameters={
                "coefficient": schedule.coefficient,
                "intercept": schedule.intercept,
                "innovation_scale": schedule.innovation_scale,
                "strength": torch.tensor(
                    float(strength), device=self.device, dtype=self.dtype
                ),
            },
            name=f"switch_ar/{schedule.regime.value}",
        )

    def sample(self, *args, **kwargs) -> torch.Tensor:
        """Generate and return only the target tensor."""

        return self.generate(*args, **kwargs).target

    __call__ = generate


def generate_switch_ar(
    length: int,
    *,
    regime: RegimeLike = Regime.TRUST,
    n_streams: int = 1,
    seed: Optional[int] = None,
    coefficient: float = 0.8,
    intercept: float = 0.0,
    noise_scale: float = 0.6,
    burn_in: int = 64,
    device: Optional[Union[str, torch.device]] = None,
    dtype: torch.dtype = torch.float32,
    **regime_kwargs,
) -> SyntheticStream:
    """Functional wrapper around :class:`SwitchAR`."""

    return SwitchAR(
        length,
        coefficient=coefficient,
        intercept=intercept,
        noise_scale=noise_scale,
        burn_in=burn_in,
        device=device,
        dtype=dtype,
    ).generate(regime=regime, n_streams=n_streams, seed=seed, **regime_kwargs)


__all__ = ["SwitchAR", "generate_switch_ar"]
