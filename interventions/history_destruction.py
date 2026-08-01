"""Causal history-destruction intervention using revealed-prefix resampling."""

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


def history_destruction(
    series: torch.Tensor,
    start: int,
    *,
    duration: Optional[int] = None,
    end: Optional[int] = None,
    channels: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    independent_channels: bool = True,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Replace a block with samples drawn only from times before ``start``.

    Prefix bootstrap preserves empirical marginal values while removing the
    local ordered relationship to recent history. No observation at or after the
    intervention boundary is used to construct a replacement.
    """

    values, squeezed = canonical_series(series)
    start, stop = interval(values.shape[1], start, duration=duration, end=end)
    if start == 0:
        raise ValueError("history destruction requires a non-empty revealed prefix")
    selected = channel_indices(values.shape[2], channels, values.device)
    random = random_generator(values.device, seed, generator)
    index_channels = selected.numel() if independent_channels else 1
    indices = torch.randint(
        0,
        start,
        (values.shape[0], stop - start, index_channels),
        device=values.device,
        generator=random,
    )
    if not independent_channels:
        indices = indices.expand(-1, -1, selected.numel())
    source = values[:, :start].index_select(-1, selected)
    replacements = torch.gather(source, dim=1, index=indices)
    result = values.clone()
    result[:, start:stop, selected] = replacements
    return restore_series(result, squeezed)


apply_history_destruction = history_destruction
inject_history_destruction = history_destruction


__all__ = [
    "apply_history_destruction",
    "history_destruction",
    "inject_history_destruction",
]
