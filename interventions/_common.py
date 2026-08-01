"""Shape, interval, and random-state helpers for causal interventions."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch


def canonical_series(series: torch.Tensor) -> tuple[torch.Tensor, bool]:
    values = torch.as_tensor(series)
    if not values.is_floating_point():
        raise TypeError("series must use a floating-point dtype")
    if values.ndim == 2:
        return values.unsqueeze(0), True
    if values.ndim == 3:
        return values, False
    raise ValueError("series must have shape [time, channels] or [batch, time, channels]")


def restore_series(series: torch.Tensor, squeezed: bool) -> torch.Tensor:
    return series.squeeze(0) if squeezed else series


def interval(
    length: int,
    start: int,
    *,
    duration: Optional[int] = None,
    end: Optional[int] = None,
) -> tuple[int, int]:
    start = int(start)
    if start < 0 or start >= length:
        raise ValueError("start must identify an observed time point")
    if duration is not None and end is not None:
        raise ValueError("Pass either duration or end, not both")
    if end is None:
        stop = length if duration is None else start + int(duration)
    else:
        stop = int(end)
    if stop <= start or stop > length:
        raise ValueError("the intervention interval must be non-empty and within the series")
    return start, stop


def channel_indices(
    n_channels: int,
    channels: Optional[Union[int, Sequence[int], torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    if channels is None:
        return torch.arange(n_channels, device=device, dtype=torch.long)
    if isinstance(channels, int):
        values = torch.tensor([channels], device=device, dtype=torch.long)
    elif isinstance(channels, torch.Tensor):
        values = channels.to(device=device, dtype=torch.long).flatten()
    else:
        values = torch.tensor(list(channels), device=device, dtype=torch.long)
    if values.numel() == 0:
        raise ValueError("channels cannot be empty")
    if bool(((values < 0) | (values >= n_channels)).any()):
        raise ValueError("channel index out of range")
    if torch.unique(values).numel() != values.numel():
        raise ValueError("channels must not contain duplicates")
    return values


def random_generator(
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


__all__ = [
    "canonical_series",
    "channel_indices",
    "interval",
    "random_generator",
    "restore_series",
]
