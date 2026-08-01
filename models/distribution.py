"""Distribution container returned by every HEART forecaster."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor


HorizonSelection = int | slice | Sequence[int] | Tensor


@dataclass(frozen=True)
class ForecastDistribution:
    """Independent Gaussian forecast parameters with shape ``[B, H, C]``.

    The class deliberately remains a lightweight tensor container. Scoring code
    can therefore decide how to aggregate coordinates without inheriting the
    event semantics of ``torch.distributions.Independent``.
    """

    mean: Tensor
    scale: Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.mean, Tensor) or not isinstance(self.scale, Tensor):
            raise TypeError("mean and scale must be torch.Tensor instances")
        if self.mean.ndim != 3:
            raise ValueError(
                f"mean must have shape [batch, horizon, channels], got {tuple(self.mean.shape)}"
            )
        if self.scale.shape != self.mean.shape:
            raise ValueError(
                "mean and scale must have identical shapes, got "
                f"{tuple(self.mean.shape)} and {tuple(self.scale.shape)}"
            )
        if self.scale.dtype != self.mean.dtype:
            raise ValueError("mean and scale must have the same dtype")
        if self.scale.device != self.mean.device:
            raise ValueError("mean and scale must be on the same device")
        if not torch.is_floating_point(self.mean):
            raise TypeError("mean and scale must use a floating-point dtype")
        if not bool(torch.isfinite(self.mean).all()):
            raise ValueError("mean must contain only finite values")
        if not bool(torch.isfinite(self.scale).all()):
            raise ValueError("scale must contain only finite values")
        if bool((self.scale <= 0).any()):
            raise ValueError("scale must be strictly positive")

    @property
    def shape(self) -> torch.Size:
        return self.mean.shape

    @property
    def device(self) -> torch.device:
        return self.mean.device

    @property
    def dtype(self) -> torch.dtype:
        return self.mean.dtype

    def detach(self) -> "ForecastDistribution":
        """Return an immutable snapshot detached from the autograd graph."""

        return type(self)(mean=self.mean.detach(), scale=self.scale.detach())

    def to(self, *args: Any, **kwargs: Any) -> "ForecastDistribution":
        """Move/cast both tensors using ``Tensor.to`` semantics."""

        return type(self)(
            mean=self.mean.to(*args, **kwargs),
            scale=self.scale.to(*args, **kwargs),
        )

    def select_horizon(self, selection: HorizonSelection) -> "ForecastDistribution":
        """Select horizon coordinates while preserving the three-dimensional API.

        Integer selection keeps a singleton horizon dimension. A tensor index is
        moved to the forecast device so snapshots can be indexed after ``to``.
        """

        if isinstance(selection, int):
            horizon = self.mean.shape[1]
            index = selection + horizon if selection < 0 else selection
            if index < 0 or index >= horizon:
                raise IndexError(
                    f"horizon index {selection} is out of range for horizon {horizon}"
                )
            selected_mean = self.mean[:, index : index + 1, :]
            selected_scale = self.scale[:, index : index + 1, :]
        elif isinstance(selection, slice):
            selected_mean = self.mean[:, selection, :]
            selected_scale = self.scale[:, selection, :]
        else:
            index = torch.as_tensor(selection, dtype=torch.long, device=self.device)
            if index.ndim != 1:
                raise ValueError("horizon indices must be one-dimensional")
            selected_mean = self.mean.index_select(1, index)
            selected_scale = self.scale.index_select(1, index)

        return type(self)(mean=selected_mean, scale=selected_scale)

    def select_horizons(self, selection: HorizonSelection) -> "ForecastDistribution":
        """Alias for :meth:`select_horizon`."""

        return self.select_horizon(selection)
