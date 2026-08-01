"""Local CSV loader with the Time-Series-Library forecasting protocol."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler

from .chronological_split import SplitBoundaries
from .context_builder import CONTEXT_NAMES, build_calendar_context


@dataclass
class LoadedSeries:
    name: str
    values: torch.Tensor
    context: torch.Tensor
    missing_mask: torch.Tensor
    timestamps: pd.DatetimeIndex
    columns: tuple[str, ...]
    context_names: tuple[str, ...]
    boundaries: SplitBoundaries
    scaler: StandardScaler

    @property
    def channels(self) -> int:
        return int(self.values.shape[-1])

    @property
    def context_dim(self) -> int:
        # Forecast context appends one causal history-missingness rate per
        # target channel at each origin; see causal_window.origin_context.
        return int(self.context.shape[-1] + self.channels)

    @property
    def forecast_context_names(self) -> tuple[str, ...]:
        missing = tuple(f"history_missing_rate:{column}" for column in self.columns)
        return self.context_names + missing

    def inverse_transform(self, values: torch.Tensor | np.ndarray) -> np.ndarray:
        array = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
        shape = array.shape
        return self.scaler.inverse_transform(array.reshape(-1, shape[-1])).reshape(shape)


def _array_sha256(array: np.ndarray, dtype: np.dtype[Any]) -> str:
    canonical = np.ascontiguousarray(np.asarray(array).astype(dtype, copy=False))
    digest = hashlib.sha256()
    digest.update(json.dumps(list(canonical.shape), separators=(",", ":")).encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def dataset_fingerprint(series: LoadedSeries) -> dict[str, Any]:
    """Return a JSON/checkpoint-safe identity for loaded dataset contents.

    The identity is path-independent: moving an unchanged CSV does not alter
    it, while changes to time coordinates, values, missingness, scaling, or
    split boundaries do.
    """

    timestamp_ns = np.asarray(series.timestamps.asi8, dtype="<i8")
    values = series.values.detach().cpu().numpy()
    context = series.context.detach().cpu().numpy()
    missing = series.missing_mask.detach().cpu().numpy()
    scaler = {
        "mean": np.asarray(series.scaler.mean_, dtype=np.float64).tolist(),
        "scale": np.asarray(series.scaler.scale_, dtype=np.float64).tolist(),
        "var": np.asarray(series.scaler.var_, dtype=np.float64).tolist(),
        "n_samples_seen": np.asarray(series.scaler.n_samples_seen_).reshape(-1).tolist(),
    }
    components: dict[str, Any] = {
        "version": 1,
        "algorithm": "sha256",
        "name": series.name,
        "rows": int(series.values.shape[0]),
        "channels": int(series.values.shape[1]),
        "columns": list(series.columns),
        "context_names": list(series.context_names),
        "timezone": str(series.timestamps.tz) if series.timestamps.tz is not None else None,
        "timestamp_start": series.timestamps[0].isoformat(),
        "timestamp_end": series.timestamps[-1].isoformat(),
        "timestamps_sha256": _array_sha256(timestamp_ns, np.dtype("<i8")),
        "values_sha256": _array_sha256(values, np.dtype("<f4")),
        "context_sha256": _array_sha256(context, np.dtype("<f4")),
        "missing_mask_sha256": _array_sha256(missing, np.dtype("u1")),
        "scaler": scaler,
        "boundaries": {
            "total": int(series.boundaries.total),
            "train_end": int(series.boundaries.train_end),
            "val_end": int(series.boundaries.val_end),
        },
    }
    canonical = json.dumps(
        components, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return {**components, "digest": hashlib.sha256(canonical).hexdigest()}


def _deduplicate_weather_rows(
    frame: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    *,
    date_column: str,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Drop exact Weather duplicates and reject conflicting observations."""

    duplicate_times = timestamps[timestamps.duplicated(keep=False)].unique()
    content_columns = [column for column in frame.columns if column != date_column]
    for timestamp in duplicate_times:
        positions = np.flatnonzero(timestamps == timestamp)
        group = frame.iloc[positions][content_columns]
        first = group.iloc[0]
        if not all(row.equals(first) for _, row in group.iloc[1:].iterrows()):
            raise ValueError(
                f"Weather contains conflicting rows for timestamp {timestamp!s}"
            )
    keep = ~timestamps.duplicated(keep="first")
    deduplicated = frame.loc[keep].reset_index(drop=True)
    return deduplicated, pd.DatetimeIndex(timestamps[keep])


def _read_config(config: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    path = Path(config)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"dataset config must be a mapping: {path}")
    return loaded


def _resolve_csv(cfg: Mapping[str, Any], data_root: str | Path | None) -> Path:
    configured_files = [Path(str(cfg["file"]))]
    configured_files.extend(Path(str(item)) for item in cfg.get("file_aliases", []))
    root = Path(data_root) if data_root is not None else Path("data/raw")
    candidates: list[Path] = []
    for configured in configured_files:
        if configured.is_absolute():
            candidates.append(configured)
        else:
            candidates.extend((root / str(cfg["name"]) / configured, root / configured))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if data_root is not None and root.exists():
        matches: list[Path] = []
        for configured in configured_files:
            matches.extend(path for path in root.rglob(configured.name) if path.is_file())
        unique = sorted(set(matches))
        if len(unique) == 1:
            return unique[0]
        if len(unique) > 1:
            rendered = ", ".join(str(path.resolve()) for path in unique)
            raise FileNotFoundError(f"dataset filename is ambiguous under data_root: {rendered}")
    rendered = ", ".join(str(path.resolve()) for path in candidates)
    raise FileNotFoundError(
        f"dataset CSV not found; checked {rendered}. Place TSLib CSVs under data/raw/<dataset>/"
    )


def _numeric_columns(
    frame: pd.DataFrame,
    date_column: str,
    configured: Sequence[str] | str | None,
) -> list[str]:
    if configured and configured != "all":
        columns = [str(column) for column in configured]
    else:
        columns = [column for column in frame.columns if column != date_column]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"configured columns absent from CSV: {missing}")
    for column in columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    if not columns:
        raise ValueError("dataset has no target columns")
    return columns


def load_series(
    config: str | Path | Mapping[str, Any],
    data_root: str | Path | None = None,
) -> LoadedSeries:
    """Load and standardize a series using training coordinates only.

    This is a narrow local-data adapter to TSLib's long-term forecasting
    protocol. It intentionally avoids TSLib's optional Hugging Face and sktime
    imports, while preserving its chronological windows and train-only scaler.
    """

    cfg = _read_config(config)
    csv_path = _resolve_csv(cfg, data_root)
    frame = pd.read_csv(csv_path)
    date_column = str(cfg.get("date_column", "date"))
    if date_column not in frame:
        raise ValueError(f"date column {date_column!r} not found in {csv_path}")
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame[date_column], errors="raise"))
    if not timestamps.is_monotonic_increasing:
        raise ValueError("timestamps must be chronological")

    columns = _numeric_columns(frame, date_column, cfg.get("columns", "all"))
    if timestamps.has_duplicates:
        if str(cfg.get("name", "")).casefold() != "weather":
            raise ValueError("timestamps must be unique")
        frame, timestamps = _deduplicate_weather_rows(
            frame, timestamps, date_column=date_column
        )
    raw = frame[columns].to_numpy(dtype=np.float64)
    missing_mask = np.isnan(raw)
    splits = cfg.get("split", {})
    boundaries = SplitBoundaries.from_ratios(
        total=len(raw),
        train_ratio=float(splits.get("train", 0.7)),
        val_ratio=float(splits.get("val", 0.1)),
        test_ratio=float(splits.get("test", 0.2)),
    )

    train_raw = raw[: boundaries.train_end]
    train_means = np.nanmean(train_raw, axis=0)
    if np.isnan(train_means).any():
        bad = [columns[i] for i in np.flatnonzero(np.isnan(train_means))]
        raise ValueError(f"columns contain no observed training values: {bad}")
    filled = np.where(missing_mask, train_means[None, :], raw)
    scaler = StandardScaler().fit(filled[: boundaries.train_end])
    values = scaler.transform(filled).astype(np.float32)
    context = build_calendar_context(timestamps)

    return LoadedSeries(
        name=str(cfg["name"]),
        values=torch.from_numpy(values),
        context=torch.from_numpy(context),
        missing_mask=torch.from_numpy(missing_mask),
        timestamps=timestamps,
        columns=tuple(columns),
        context_names=CONTEXT_NAMES,
        boundaries=boundaries,
        scaler=scaler,
    )


def series_from_tensor(
    values: torch.Tensor | np.ndarray,
    *,
    name: str = "synthetic",
    context: torch.Tensor | np.ndarray | None = None,
    train_ratio: float = 0.6,
    val_ratio: float = 0.1,
    test_ratio: float = 0.3,
) -> LoadedSeries:
    """Create a train-standardized series bundle for controlled experiments."""

    raw = torch.as_tensor(values).detach().cpu().numpy()
    if raw.ndim != 2 or raw.shape[0] < 3 or raw.shape[1] < 1:
        raise ValueError("values must have shape [time, channels]")
    raw = raw.astype(np.float64, copy=False)
    boundaries = SplitBoundaries.from_ratios(
        raw.shape[0], train_ratio, val_ratio, test_ratio
    )
    missing = np.isnan(raw)
    train_means = np.nanmean(raw[: boundaries.train_end], axis=0)
    if np.isnan(train_means).any():
        raise ValueError("every channel needs an observed training value")
    filled = np.where(missing, train_means[None, :], raw)
    scaler = StandardScaler().fit(filled[: boundaries.train_end])
    standardized = scaler.transform(filled).astype(np.float32)
    if context is None:
        known_context = np.empty((raw.shape[0], 0), dtype=np.float32)
    else:
        known_context = torch.as_tensor(context).detach().cpu().numpy().astype(np.float32)
        if known_context.ndim != 2 or known_context.shape[0] != raw.shape[0]:
            raise ValueError("context must have shape [time, features]")
    timestamps = pd.date_range("2000-01-01", periods=raw.shape[0], freq="h")
    columns = tuple(f"y{index}" for index in range(raw.shape[1]))
    context_names = tuple(f"z{index}" for index in range(known_context.shape[1]))
    return LoadedSeries(
        name=name,
        values=torch.from_numpy(standardized),
        context=torch.from_numpy(known_context),
        missing_mask=torch.from_numpy(missing),
        timestamps=timestamps,
        columns=columns,
        context_names=context_names,
        boundaries=boundaries,
        scaler=scaler,
    )
