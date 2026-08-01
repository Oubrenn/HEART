"""Learnable causal affine regime shifts."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from ._common import canonical_series, channel_indices, interval, restore_series


def _default_mixing(
    n_channels: int,
    strength: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    identity = torch.eye(n_channels, device=device, dtype=dtype)
    if n_channels == 1:
        return (1.0 + float(strength)) * identity
    cross_channel = torch.roll(identity, shifts=1, dims=1)
    return (1.0 - float(strength)) * identity + float(strength) * cross_channel


def regime_shift(
    series: torch.Tensor,
    start: int,
    *,
    duration: Optional[int] = None,
    end: Optional[int] = None,
    strength: float = 0.5,
    offset: Union[float, torch.Tensor] = 0.0,
    mixing: Optional[torch.Tensor] = None,
    channels: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
) -> torch.Tensor:
    """Apply a fixed contemporaneous mapping from ``start`` onward.

    The mapping uses only the current observation. It therefore changes the
    learnable mechanism without reading any future target value. Input tensors
    are never modified in place.
    """

    values, squeezed = canonical_series(series)
    start, stop = interval(values.shape[1], start, duration=duration, end=end)
    selected = channel_indices(values.shape[2], channels, values.device)
    if mixing is None:
        transform = _default_mixing(
            values.shape[2], strength, device=values.device, dtype=values.dtype
        )
    else:
        transform = torch.as_tensor(mixing, device=values.device, dtype=values.dtype)
        expected = (values.shape[2], values.shape[2])
        if transform.shape != expected:
            raise ValueError(f"mixing must have shape {expected}")
    shifted = values[:, start:stop] @ transform.T
    shifted = shifted + torch.as_tensor(offset, device=values.device, dtype=values.dtype)
    result = values.clone()
    result[:, start:stop, selected] = shifted.index_select(-1, selected)
    return restore_series(result, squeezed)


apply_regime_shift = regime_shift
inject_regime_shift = regime_shift


__all__ = ["apply_regime_shift", "inject_regime_shift", "regime_shift"]
