"""Chronological split boundaries matching the TAFAS/TSLib protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SplitBoundaries:
    """Target-coordinate boundaries for train, validation, and test.

    Validation and test windows may use history before their target boundary,
    but every target coordinate remains inside its own split.
    """

    total: int
    train_end: int
    val_end: int

    @classmethod
    def from_ratios(
        cls,
        total: int,
        train_ratio: float,
        val_ratio: float,
        test_ratio: float,
    ) -> "SplitBoundaries":
        if total <= 0:
            raise ValueError("total must be positive")
        ratios = (train_ratio, val_ratio, test_ratio)
        if any(r <= 0 for r in ratios):
            raise ValueError("all split ratios must be positive")
        if abs(sum(ratios) - 1.0) > 1e-8:
            raise ValueError("split ratios must sum to one")
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        if not 0 < train_end < val_end < total:
            raise ValueError("split ratios produce an empty split")
        return cls(total=total, train_end=train_end, val_end=val_end)

    def target_bounds(self, split: str) -> tuple[int, int]:
        split = split.lower()
        if split == "train":
            return 0, self.train_end
        if split in {"val", "validation"}:
            return self.train_end, self.val_end
        if split == "test":
            return self.val_end, self.total
        raise ValueError(f"unknown split: {split}")

    def origins(self, split: str, lookback: int, horizon: int) -> range:
        if lookback <= 0 or horizon <= 0:
            raise ValueError("lookback and horizon must be positive")
        target_start, target_end = self.target_bounds(split)
        first = max(lookback, target_start)
        last_exclusive = target_end - horizon + 1
        return range(first, max(first, last_exclusive))

    def assert_origins_causal(
        self,
        split: str,
        origins: Iterable[int],
        lookback: int,
        horizon: int,
    ) -> None:
        target_start, target_end = self.target_bounds(split)
        for origin in origins:
            if origin - lookback < 0:
                raise AssertionError("history begins before the series")
            if origin < target_start or origin + horizon > target_end:
                raise AssertionError("forecast target crosses a split boundary")

