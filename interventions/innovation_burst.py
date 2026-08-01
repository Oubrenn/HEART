"""Transient, causally scaled innovation bursts."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from ._common import (
    canonical_series,
    channel_indices,
    interval,
    random_generator,
    restore_series,
)


def innovation_burst(
    series: torch.Tensor,
    start: int,
    *,
    duration: Optional[int] = None,
    end: Optional[int] = None,
    scale: float = 4.0,
    channels: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    minimum_scale: float = 1e-6,
) -> torch.Tensor:
    """Add zero-mean innovations scaled only from the revealed prefix.

    ``scale`` multiplies the per-stream, per-channel standard deviation computed
    from observations strictly before ``start``. At ``start=0`` a unit scale is
    used because no revealed values exist.
    """

    if scale <= 0:
        raise ValueError("scale must be positive")
    if minimum_scale <= 0:
        raise ValueError("minimum_scale must be positive")
    values, squeezed = canonical_series(series)
    start, stop = interval(values.shape[1], start, duration=duration, end=end)
    selected = channel_indices(values.shape[2], channels, values.device)
    random = random_generator(values.device, seed, generator)
    if start == 0:
        baseline = torch.ones(
            values.shape[0], 1, values.shape[2], device=values.device, dtype=values.dtype
        )
    else:
        baseline = values[:, :start].std(dim=1, unbiased=False, keepdim=True)
        baseline = baseline.clamp_min(float(minimum_scale))
    noise = torch.randn(
        values.shape[0],
        stop - start,
        selected.numel(),
        device=values.device,
        dtype=values.dtype,
        generator=random,
    )
    selected_scale = baseline.index_select(-1, selected)
    result = values.clone()
    result[:, start:stop, selected] += float(scale) * selected_scale * noise
    return restore_series(result, squeezed)


apply_innovation_burst = innovation_burst
inject_innovation_burst = innovation_burst


__all__ = [
    "apply_innovation_burst",
    "inject_innovation_burst",
    "innovation_burst",
]
