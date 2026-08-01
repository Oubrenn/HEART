"""Causal aggregate buffer for history-ablated references."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MarginalStats:
    mean: torch.Tensor
    scale: torch.Tensor


class MarginalBuffer:
    """Stores revealed values and exposes order-free marginal statistics."""

    def __init__(self, channels: int, max_size: int = 336, min_scale: float = 1e-4):
        if channels <= 0 or max_size <= 1:
            raise ValueError("channels must be positive and max_size must exceed one")
        self.channels = int(channels)
        self.max_size = int(max_size)
        self.min_scale = float(min_scale)
        self._values: deque[torch.Tensor] = deque(maxlen=max_size)
        self._contexts: deque[torch.Tensor] = deque(maxlen=max_size)
        self._times: deque[int] = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self._values)

    @property
    def latest_time(self) -> int | None:
        return self._times[-1] if self._times else None

    def append(self, timestamp: int, value: torch.Tensor, context: torch.Tensor) -> None:
        if self._times and timestamp <= self._times[-1]:
            raise ValueError("reveals must be appended in strictly increasing order")
        value = torch.as_tensor(value).detach().reshape(-1).cpu()
        context = torch.as_tensor(context).detach().reshape(-1).cpu()
        if value.numel() != self.channels:
            raise ValueError("revealed value has the wrong channel count")
        self._times.append(int(timestamp))
        self._values.append(value)
        self._contexts.append(context)

    def stats(self, device: torch.device | str | None = None) -> MarginalStats:
        if not self._values:
            mean = torch.zeros(self.channels)
            scale = torch.ones(self.channels)
        else:
            values = torch.stack(tuple(self._values))
            mean = values.mean(dim=0)
            scale = values.std(dim=0, unbiased=False).clamp_min(self.min_scale)
        if device is not None:
            mean, scale = mean.to(device), scale.to(device)
        return MarginalStats(mean=mean, scale=scale)

    def sample(
        self,
        length: int,
        num_samples: int = 1,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample exchangeable pseudo-history without preserving recent order."""

        if length <= 0 or num_samples <= 0:
            raise ValueError("length and num_samples must be positive")
        stats = self.stats(device=device)
        noise = torch.randn(
            num_samples,
            length,
            self.channels,
            device=stats.mean.device,
            generator=generator,
        )
        return stats.mean.view(1, 1, -1) + noise * stats.scale.view(1, 1, -1)

    def snapshot(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self._values:
            return (
                torch.empty(0, self.channels),
                torch.empty(0, 0),
                torch.empty(0, dtype=torch.long),
            )
        return (
            torch.stack(tuple(self._values)),
            torch.stack(tuple(self._contexts)),
            torch.tensor(tuple(self._times), dtype=torch.long),
        )

