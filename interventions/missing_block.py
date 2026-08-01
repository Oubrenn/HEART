"""Contiguous missing-value intervention."""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch

from ._common import canonical_series, channel_indices, interval, restore_series


def missing_block(
    series: torch.Tensor,
    start: int,
    *,
    duration: Optional[int] = None,
    end: Optional[int] = None,
    channels: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
    fill_value: float = float("nan"),
    return_mask: bool = False,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Hide a contiguous block and optionally return its boolean missing mask."""

    values, squeezed = canonical_series(series)
    start, stop = interval(values.shape[1], start, duration=duration, end=end)
    selected = channel_indices(values.shape[2], channels, values.device)
    result = values.clone()
    result[:, start:stop, selected] = torch.as_tensor(
        fill_value, device=values.device, dtype=values.dtype
    )
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, start:stop, selected] = True
    result = restore_series(result, squeezed)
    if return_mask:
        return result, restore_series(mask, squeezed)
    return result


apply_missing_block = missing_block
inject_missing_block = missing_block


__all__ = ["apply_missing_block", "inject_missing_block", "missing_block"]
