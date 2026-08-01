"""Known-at-origin calendar context used by every backbone."""

from __future__ import annotations

import numpy as np
import pandas as pd


CONTEXT_NAMES = (
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "yearday_sin",
    "yearday_cos",
)


def _cycle(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * np.pi * values.astype(np.float64) / period
    return np.sin(angle), np.cos(angle)


def build_calendar_context(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Return deterministic timestamp features without target information."""

    hour = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    weekday = timestamps.dayofweek.to_numpy()
    month = timestamps.month.to_numpy() - 1
    yearday = timestamps.dayofyear.to_numpy() - 1
    columns = (
        *_cycle(hour, 24.0),
        *_cycle(weekday, 7.0),
        *_cycle(month, 12.0),
        *_cycle(yearday, 366.0),
    )
    return np.stack(columns, axis=-1).astype(np.float32)

