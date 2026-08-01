"""Offline probabilistic pretraining and validation calibration."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hmac
import math
from pathlib import Path
import platform
from typing import Any, Iterator, Mapping
import zipfile

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from data.causal_window import CausalWindowDataset
from data.causal_statistics import CausalPrefixMoments
from data.dataset_loader import LoadedSeries
from heart.history_ablation import ContextOnlyReferenceBuilder
from heart.proper_scores import gaussian_crps, gaussian_nll
from models import (
    ForecastDistribution,
    MatchedReferenceForecaster,
    MODEL_REGISTRY,
    ReferenceForecaster,
    build_forecaster,
)


CHECKPOINT_FORMAT_VERSION = 3
SUPPORTED_CHECKPOINT_FORMATS = frozenset({1, 2, CHECKPOINT_FORMAT_VERSION})
DEFAULT_MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_CHECKPOINT_TENSOR_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_MODEL_PARAMETERS = 50_000_000
_MAX_ARCHIVE_ENTRIES = 50_000
_MAX_STATE_TENSORS = 20_000
_MAX_TENSOR_RANK = 8
_MAX_SEQUENCE_LENGTH = 16_384
_MAX_CHANNELS = 4_096
_MAX_CONTEXT_FEATURES = 16_384
_MAX_HIDDEN_DIMENSION = 16_384
_MAX_LAYERS = 64
_MAX_HEADS = 256
_MAX_METADATA_ITEMS = 512
_MAX_METADATA_STRING = 4_096


def _strict_int(
    value: object,
    name: str,
    *,
    minimum: int,
    maximum: int,
) -> int:
    if type(value) is not int:
        raise TypeError(f"checkpoint {name} must be an integer")
    result = int(value)
    if not minimum <= result <= maximum:
        raise ValueError(
            f"checkpoint {name} must be between {minimum} and {maximum}"
        )
    return result


def _finite_float(
    value: object,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"checkpoint {name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"checkpoint {name} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"checkpoint {name} must be at least {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"checkpoint {name} must be at most {maximum}")
    return result


def _short_string(value: object, name: str, *, maximum: int = 256) -> str:
    if not isinstance(value, str):
        raise TypeError(f"checkpoint {name} must be a string")
    if not value or len(value) > maximum or "\x00" in value:
        raise ValueError(
            f"checkpoint {name} must be a non-empty string of at most {maximum} characters"
        )
    return value


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"checkpoint {name} must be a mapping")
    if len(value) > _MAX_METADATA_ITEMS:
        raise ValueError(f"checkpoint {name} contains too many entries")
    for key in value:
        _short_string(key, f"{name} key")
    return value


def _validate_flat_metadata(value: object, name: str) -> None:
    metadata = _mapping(value, name)
    for key, item in metadata.items():
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, str):
            _short_string(item, f"{name}.{key}", maximum=_MAX_METADATA_STRING)
            continue
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            _finite_float(item, f"{name}.{key}")
            continue
        raise TypeError(
            f"checkpoint {name}.{key} must be a scalar string, number, bool, or null"
        )


def _normalize_model_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    if normalized not in MODEL_REGISTRY:
        raise ValueError(f"checkpoint names unknown model {name!r}")
    return normalized


def _model_family(normalized_name: str) -> str:
    model_class = MODEL_REGISTRY[normalized_name]
    class_name = model_class.__name__.lower()
    if "dlinear" in class_name:
        return "dlinear"
    if "itransformer" in class_name:
        return "itransformer"
    if "patchtst" in class_name:
        return "patchtst"
    if "reference" in class_name:
        return "reference"
    raise ValueError(f"checkpoint model class {model_class.__name__!r} is unsupported")


def _validate_model_kwargs(
    value: object,
    *,
    model_name: str,
) -> dict[str, Any]:
    kwargs = dict(_mapping(value, "model_kwargs"))
    family = _model_family(model_name)
    common = {"lookback", "horizon", "channels", "context_features", "min_scale"}
    family_keys = {
        "dlinear": {"moving_avg", "individual"},
        "itransformer": {
            "d_model",
            "n_heads",
            "e_layers",
            "d_ff",
            "factor",
            "dropout",
            "activation",
            "embed",
            "freq",
        },
        "patchtst": {
            "d_model",
            "n_heads",
            "e_layers",
            "d_ff",
            "factor",
            "dropout",
            "activation",
            "patch_len",
            "stride",
        },
        "reference": {"hidden_size"},
    }[family]
    missing = {"lookback", "horizon", "channels", "context_features"} - kwargs.keys()
    unknown = kwargs.keys() - common - family_keys
    if missing:
        raise ValueError(f"checkpoint model_kwargs is missing {sorted(missing)}")
    if unknown:
        raise ValueError(f"checkpoint model_kwargs has unknown keys {sorted(unknown)}")

    lookback = _strict_int(
        kwargs["lookback"], "model_kwargs.lookback", minimum=1, maximum=_MAX_SEQUENCE_LENGTH
    )
    _strict_int(
        kwargs["horizon"], "model_kwargs.horizon", minimum=1, maximum=_MAX_SEQUENCE_LENGTH
    )
    _strict_int(
        kwargs["channels"], "model_kwargs.channels", minimum=1, maximum=_MAX_CHANNELS
    )
    _strict_int(
        kwargs["context_features"],
        "model_kwargs.context_features",
        minimum=0,
        maximum=_MAX_CONTEXT_FEATURES,
    )
    if "min_scale" in kwargs:
        _finite_float(
            kwargs["min_scale"], "model_kwargs.min_scale", minimum=1e-12, maximum=1e6
        )

    if family == "dlinear":
        if "moving_avg" in kwargs:
            _strict_int(
                kwargs["moving_avg"],
                "model_kwargs.moving_avg",
                minimum=1,
                maximum=_MAX_SEQUENCE_LENGTH,
            )
        if "individual" in kwargs and type(kwargs["individual"]) is not bool:
            raise TypeError("checkpoint model_kwargs.individual must be a bool")
    elif family in {"itransformer", "patchtst"}:
        d_model = _strict_int(
            kwargs.get("d_model", 128),
            "model_kwargs.d_model",
            minimum=1,
            maximum=_MAX_HIDDEN_DIMENSION,
        )
        n_heads = _strict_int(
            kwargs.get("n_heads", 4),
            "model_kwargs.n_heads",
            minimum=1,
            maximum=_MAX_HEADS,
        )
        if d_model % n_heads:
            raise ValueError("checkpoint d_model must be divisible by n_heads")
        _strict_int(
            kwargs.get("e_layers", 2),
            "model_kwargs.e_layers",
            minimum=1,
            maximum=_MAX_LAYERS,
        )
        _strict_int(
            kwargs.get("d_ff", 256),
            "model_kwargs.d_ff",
            minimum=1,
            maximum=_MAX_HIDDEN_DIMENSION,
        )
        _strict_int(
            kwargs.get("factor", 1),
            "model_kwargs.factor",
            minimum=1,
            maximum=_MAX_HIDDEN_DIMENSION,
        )
        _finite_float(
            kwargs.get("dropout", 0.1),
            "model_kwargs.dropout",
            minimum=0.0,
            maximum=1.0 - 1e-12,
        )
        if "activation" in kwargs:
            activation = _short_string(
                kwargs["activation"], "model_kwargs.activation", maximum=32
            )
            if activation not in {"gelu", "relu"}:
                raise ValueError("checkpoint activation must be 'gelu' or 'relu'")
        for key in ("embed", "freq"):
            if key in kwargs:
                _short_string(kwargs[key], f"model_kwargs.{key}", maximum=32)
        if family == "patchtst":
            patch_len = _strict_int(
                kwargs.get("patch_len", 16),
                "model_kwargs.patch_len",
                minimum=1,
                maximum=_MAX_SEQUENCE_LENGTH,
            )
            stride = _strict_int(
                kwargs.get("stride", 8),
                "model_kwargs.stride",
                minimum=1,
                maximum=_MAX_SEQUENCE_LENGTH,
            )
            if patch_len > lookback + stride:
                raise ValueError("checkpoint patch_len exceeds lookback plus stride")
    return kwargs


def _validate_reference_kwargs(
    value: object,
    *,
    reference_type: str | None,
    model_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    kwargs = dict(_mapping(value, "reference_kwargs"))
    if reference_type == "matched_backbone":
        allowed = {"reference_context_features", "hidden_size"}
        required = {"reference_context_features"}
        if kwargs.keys() - allowed or required - kwargs.keys():
            raise ValueError("checkpoint matched reference_kwargs has an invalid schema")
        _strict_int(
            kwargs["reference_context_features"],
            "reference_kwargs.reference_context_features",
            minimum=1,
            maximum=_MAX_CONTEXT_FEATURES,
        )
        _strict_int(
            kwargs.get("hidden_size", 64),
            "reference_kwargs.hidden_size",
            minimum=1,
            maximum=_MAX_HIDDEN_DIMENSION,
        )
        return kwargs

    allowed = {"horizon", "channels", "context_features", "hidden_size", "min_scale"}
    required = {"horizon", "channels", "context_features"}
    if kwargs.keys() - allowed or required - kwargs.keys():
        raise ValueError("checkpoint legacy reference_kwargs has an invalid schema")
    horizon = _strict_int(
        kwargs["horizon"],
        "reference_kwargs.horizon",
        minimum=1,
        maximum=_MAX_SEQUENCE_LENGTH,
    )
    channels = _strict_int(
        kwargs["channels"],
        "reference_kwargs.channels",
        minimum=1,
        maximum=_MAX_CHANNELS,
    )
    _strict_int(
        kwargs["context_features"],
        "reference_kwargs.context_features",
        minimum=1,
        maximum=_MAX_CONTEXT_FEATURES,
    )
    _strict_int(
        kwargs.get("hidden_size", 64),
        "reference_kwargs.hidden_size",
        minimum=1,
        maximum=_MAX_HIDDEN_DIMENSION,
    )
    if horizon != int(model_kwargs["horizon"]) or channels != int(model_kwargs["channels"]):
        raise ValueError("checkpoint challenger and reference dimensions do not match")
    if "min_scale" in kwargs:
        _finite_float(
            kwargs["min_scale"],
            "reference_kwargs.min_scale",
            minimum=1e-12,
            maximum=1e6,
        )
    return kwargs


def _validate_fingerprint(value: object, name: str) -> str:
    return _short_string(value, name, maximum=512)


def _validate_state_mapping(
    value: object,
    name: str,
    *,
    max_tensor_bytes: int,
) -> tuple[Mapping[str, torch.Tensor], int]:
    state = _mapping(value, name)
    if len(state) > _MAX_STATE_TENSORS:
        raise ValueError(f"checkpoint {name} contains too many tensors")
    storage_bytes = 0
    seen_storages: set[int] = set()
    for key, tensor in state.items():
        _short_string(key, f"{name} key", maximum=_MAX_METADATA_STRING)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"checkpoint {name}.{key} must be a tensor")
        if tensor.device.type != "cpu":
            raise ValueError(f"checkpoint {name}.{key} was not loaded on CPU")
        if tensor.layout is not torch.strided or tensor.is_sparse or tensor.is_quantized:
            raise ValueError(f"checkpoint {name}.{key} uses an unsupported tensor layout")
        if tensor.ndim > _MAX_TENSOR_RANK:
            raise ValueError(f"checkpoint {name}.{key} has excessive rank")
        if any(dimension < 0 or dimension > 100_000_000 for dimension in tensor.shape):
            raise ValueError(f"checkpoint {name}.{key} has an invalid tensor dimension")
        storage = tensor.untyped_storage()
        # FakeTensorMode reports checkpoint storage byte counts multiplied by
        # the element width. Recover the serialized storage size while using
        # the C++ storage identity, since all fake data pointers are zero.
        storage_size = storage.nbytes()
        if isinstance(tensor, FakeTensor):
            storage_size //= max(1, tensor.element_size())
        identity = int(storage._cdata)
        if identity not in seen_storages:
            storage_bytes += storage_size
            seen_storages.add(identity)
        if storage_bytes > max_tensor_bytes:
            raise ValueError("checkpoint tensor storage exceeds the configured byte limit")
    return state, storage_bytes


def _validate_state_compatibility(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    name: str,
) -> None:
    if actual.keys() != expected.keys():
        missing = sorted(expected.keys() - actual.keys())[:5]
        unexpected = sorted(actual.keys() - expected.keys())[:5]
        raise ValueError(
            f"checkpoint {name} keys do not match the architecture; "
            f"missing={missing}, unexpected={unexpected}"
        )
    for key, expected_tensor in expected.items():
        tensor = actual[key]
        if tensor.shape != expected_tensor.shape or tensor.dtype != expected_tensor.dtype:
            raise ValueError(
                f"checkpoint {name}.{key} has shape/dtype {tuple(tensor.shape)}/{tensor.dtype}; "
                f"expected {tuple(expected_tensor.shape)}/{expected_tensor.dtype}"
            )


def _validate_checkpoint_container(
    path: Path,
    *,
    max_file_bytes: int,
    max_uncompressed_bytes: int,
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint is not a regular file: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("checkpoint file is empty")
    if size > max_file_bytes:
        raise ValueError("checkpoint file exceeds the configured byte limit")
    if not zipfile.is_zipfile(path):
        raise ValueError("legacy non-zip checkpoint serialization is unsupported")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > _MAX_ARCHIVE_ENTRIES:
                raise ValueError("checkpoint archive contains too many entries")
            total = 0
            for entry in entries:
                if entry.flag_bits & 0x1:
                    raise ValueError("encrypted checkpoint archives are unsupported")
                total += entry.file_size
                if entry.file_size > max_uncompressed_bytes or total > max_uncompressed_bytes:
                    raise ValueError(
                        "checkpoint archive exceeds the configured uncompressed byte limit"
                    )
    except zipfile.BadZipFile as exc:
        raise ValueError("checkpoint archive is malformed") from exc


def _validate_checkpoint_payload(
    value: object,
    *,
    resolved_model_name: str | None,
    expected_dataset_fingerprint: str | None,
    expected_config_fingerprint: str | None,
    max_tensor_bytes: int,
    max_parameters: int,
) -> Mapping[str, Any]:
    payload = _mapping(value, "payload")
    allowed = {
        "format_version",
        "dataset",
        "model",
        "lookback",
        "horizon",
        "columns",
        "seed",
        "provenance",
        "fingerprints",
        "training_config",
        "model_kwargs",
        "reference_kwargs",
        "reference_type",
        "challenger_state",
        "reference_state",
        "calibration",
        "metrics",
    }
    required = {
        "format_version",
        "dataset",
        "model",
        "lookback",
        "horizon",
        "columns",
        "model_kwargs",
        "reference_kwargs",
        "challenger_state",
        "reference_state",
        "calibration",
        "metrics",
    }
    missing = required - payload.keys()
    unknown = payload.keys() - allowed
    if missing or unknown:
        raise ValueError(
            f"checkpoint payload schema mismatch; missing={sorted(missing)}, "
            f"unknown={sorted(unknown)}"
        )
    version = _strict_int(
        payload["format_version"], "format_version", minimum=1, maximum=10_000
    )
    if version not in SUPPORTED_CHECKPOINT_FORMATS:
        raise ValueError(f"unsupported checkpoint format_version {version}")
    _short_string(payload["dataset"], "dataset")
    checkpoint_model = _normalize_model_name(_short_string(payload["model"], "model"))
    if resolved_model_name is not None:
        override = _normalize_model_name(
            _short_string(resolved_model_name, "requested model")
        )
        if MODEL_REGISTRY[override] is not MODEL_REGISTRY[checkpoint_model]:
            raise ValueError("requested model type does not match checkpoint model")
        checkpoint_model = override

    lookback = _strict_int(
        payload["lookback"], "lookback", minimum=1, maximum=_MAX_SEQUENCE_LENGTH
    )
    horizon = _strict_int(
        payload["horizon"], "horizon", minimum=1, maximum=_MAX_SEQUENCE_LENGTH
    )
    columns = payload["columns"]
    if not isinstance(columns, (list, tuple)) or not columns:
        raise TypeError("checkpoint columns must be a non-empty list or tuple")
    if len(columns) > _MAX_CHANNELS:
        raise ValueError("checkpoint contains too many target columns")
    normalized_columns = tuple(
        _short_string(column, f"columns[{index}]", maximum=512)
        for index, column in enumerate(columns)
    )
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("checkpoint target columns must be unique")
    if "seed" in payload and payload["seed"] is not None:
        _strict_int(
            payload["seed"], "seed", minimum=-(2**63), maximum=2**63 - 1
        )
    if "provenance" in payload:
        _validate_flat_metadata(payload["provenance"], "provenance")
    if "training_config" in payload:
        _validate_flat_metadata(payload["training_config"], "training_config")

    fingerprints = _mapping(payload.get("fingerprints", {}), "fingerprints")
    if fingerprints.keys() - {"dataset", "config"}:
        raise ValueError("checkpoint fingerprints has unknown keys")
    normalized_fingerprints = {
        key: _validate_fingerprint(item, f"fingerprints.{key}")
        for key, item in fingerprints.items()
    }
    for key, expected in (
        ("dataset", expected_dataset_fingerprint),
        ("config", expected_config_fingerprint),
    ):
        if expected is None:
            continue
        expected = _validate_fingerprint(expected, f"expected {key} fingerprint")
        actual = normalized_fingerprints.get(key)
        if actual is None:
            raise ValueError(f"checkpoint has no {key} fingerprint")
        if not hmac.compare_digest(actual, expected):
            raise ValueError(f"checkpoint {key} fingerprint does not match")

    model_kwargs = _validate_model_kwargs(
        payload["model_kwargs"], model_name=checkpoint_model
    )
    if int(model_kwargs["lookback"]) != lookback:
        raise ValueError("checkpoint lookback disagrees with model_kwargs")
    if int(model_kwargs["horizon"]) != horizon:
        raise ValueError("checkpoint horizon disagrees with model_kwargs")
    if int(model_kwargs["channels"]) != len(normalized_columns):
        raise ValueError("checkpoint column count disagrees with model channels")
    reference_type_value = payload.get("reference_type")
    if reference_type_value is not None:
        reference_type_value = _short_string(reference_type_value, "reference_type")
        if reference_type_value != "matched_backbone":
            raise ValueError("checkpoint reference_type is unsupported")
    reference_kwargs = _validate_reference_kwargs(
        payload["reference_kwargs"],
        reference_type=reference_type_value,
        model_kwargs=model_kwargs,
    )
    challenger_state, challenger_bytes = _validate_state_mapping(
        payload["challenger_state"],
        "challenger_state",
        max_tensor_bytes=max_tensor_bytes,
    )
    reference_state, reference_bytes = _validate_state_mapping(
        payload["reference_state"],
        "reference_state",
        max_tensor_bytes=max_tensor_bytes,
    )
    if challenger_bytes + reference_bytes > max_tensor_bytes:
        raise ValueError("checkpoint combined tensor storage exceeds the byte limit")

    calibration = _mapping(payload["calibration"], "calibration")
    required_calibration = {"clip_bound"}
    if required_calibration - calibration.keys():
        raise ValueError("checkpoint calibration is missing clip_bound")
    for key, item in calibration.items():
        _finite_float(item, f"calibration.{key}")
    if float(calibration["clip_bound"]) <= 0:
        raise ValueError("checkpoint calibration.clip_bound must be positive")
    metrics = _mapping(payload["metrics"], "metrics")
    for key, item in metrics.items():
        _finite_float(item, f"metrics.{key}")

    try:
        with torch.device("meta"):
            challenger_meta = build_forecaster(checkpoint_model, **model_kwargs)
            if reference_type_value == "matched_backbone":
                reference_meta = MatchedReferenceForecaster(
                    challenger_meta, **reference_kwargs
                )
            else:
                reference_meta = ReferenceForecaster(**reference_kwargs)
    except Exception as exc:
        raise ValueError("checkpoint architecture metadata is invalid") from exc
    parameters = sum(
        parameter.numel()
        for module in (challenger_meta, reference_meta)
        for parameter in module.parameters()
    )
    if parameters > max_parameters:
        raise ValueError("checkpoint architecture exceeds the parameter limit")
    _validate_state_compatibility(
        challenger_state, challenger_meta.state_dict(), "challenger_state"
    )
    _validate_state_compatibility(
        reference_state, reference_meta.state_dict(), "reference_state"
    )
    return payload


@dataclass(frozen=True)
class WindowBatch:
    origins: torch.Tensor
    history: torch.Tensor
    context: torch.Tensor
    target: torch.Tensor
    target_times: torch.Tensor


@dataclass(frozen=True)
class PretrainResult:
    challenger: torch.nn.Module
    reference: torch.nn.Module
    model_kwargs: dict[str, Any]
    reference_kwargs: dict[str, Any]
    calibration: dict[str, float]
    metrics: dict[str, float]


def _batches(
    dataset: CausalWindowDataset,
    batch_size: int,
    *,
    shuffle: bool,
    generator: torch.Generator,
    max_batches: int | None = None,
) -> Iterator[WindowBatch]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = torch.randperm(len(dataset), generator=generator) if shuffle else torch.arange(len(dataset))
    emitted = 0
    for start in range(0, len(order), batch_size):
        if max_batches is not None and emitted >= max_batches:
            break
        windows = [dataset[int(index)] for index in order[start : start + batch_size]]
        if not windows:
            continue
        yield WindowBatch(
            origins=torch.tensor([window.origin for window in windows], dtype=torch.long),
            history=torch.stack([window.history for window in windows]),
            context=torch.stack([window.future_context for window in windows]),
            target=torch.stack([window.target for window in windows]),
            target_times=torch.stack([window.target_times for window in windows]),
        )
        emitted += 1


def _reference_context(
    builder: ContextOnlyReferenceBuilder,
    context: torch.Tensor,
    revealed_training: torch.Tensor,
) -> torch.Tensor:
    return builder.build(
        context=context,
        revealed_buffer=revealed_training,
        current_history=None,
    )


def _sanitize_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "individual",
        "moving_avg",
        "min_scale",
        "d_model",
        "n_heads",
        "e_layers",
        "d_ff",
        "factor",
        "dropout",
        "activation",
        "embed",
        "freq",
        "patch_len",
        "stride",
    }
    return {key: value for key, value in config.items() if key in allowed}


def build_model_pair(
    *,
    model_config: Mapping[str, Any],
    lookback: int,
    horizon: int,
    channels: int,
    context_features: int,
) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any], dict[str, Any]]:
    name = str(model_config.get("name", "probabilistic_dlinear"))
    model_kwargs: dict[str, Any] = {
        "lookback": lookback,
        "horizon": horizon,
        "channels": channels,
        "context_features": context_features,
        **_sanitize_model_config(model_config),
    }
    challenger = build_forecaster(name, **model_kwargs)
    builder = ContextOnlyReferenceBuilder()
    reference_kwargs = {
        "reference_context_features": builder.output_features(context_features, channels),
        "hidden_size": int(model_config.get("reference_hidden_size", 64)),
    }
    reference = MatchedReferenceForecaster(challenger, **reference_kwargs)
    return challenger, reference, model_kwargs, reference_kwargs


def pretrain(
    series: LoadedSeries,
    *,
    model_config: Mapping[str, Any],
    lookback: int,
    horizon: int,
    device: torch.device | str,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    calibration_learning_rate: float = 1e-4,
    calibration_update_steps: int = 1,
    calibration_buffer_size: int = 336,
    clipping_quantile: float = 0.995,
    seed: int = 42,
    max_batches: int | None = None,
) -> PretrainResult:
    if type(epochs) is not int or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if max_batches is not None and (
        type(max_batches) is not int or max_batches <= 0
    ):
        raise ValueError("max_batches must be a positive integer or None")
    for value, name in (
        (learning_rate, "learning_rate"),
        (calibration_learning_rate, "calibration_learning_rate"),
    ):
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if type(calibration_update_steps) is not int or calibration_update_steps < 0:
        raise ValueError("calibration_update_steps must be a non-negative integer")
    if type(calibration_buffer_size) is not int or calibration_buffer_size <= 0:
        raise ValueError("calibration_buffer_size must be a positive integer")
    if not math.isfinite(float(clipping_quantile)) or not 0.0 < float(
        clipping_quantile
    ) <= 1.0:
        raise ValueError("clipping_quantile must lie in (0, 1]")
    device = torch.device(device)
    challenger, reference, model_kwargs, reference_kwargs = build_model_pair(
        model_config=model_config,
        lookback=lookback,
        horizon=horizon,
        channels=series.channels,
        context_features=series.context_dim,
    )
    challenger.to(device)
    reference.to(device)
    optimizer_q = torch.optim.Adam(challenger.parameters(), lr=learning_rate)
    optimizer_r = torch.optim.Adam(reference.parameters(), lr=learning_rate)
    causal_training_moments = CausalPrefixMoments(
        series.values[: series.boundaries.train_end]
    )
    train_data = CausalWindowDataset(series, "train", lookback, horizon)
    if len(train_data) == 0:
        raise ValueError("training split is too short for the requested window")
    generator = torch.Generator().manual_seed(seed)

    challenger.train()
    reference.train()
    for _ in range(epochs):
        for batch in _batches(
            train_data,
            batch_size,
            shuffle=True,
            generator=generator,
            max_batches=max_batches,
        ):
            history = batch.history.to(device)
            context = batch.context.to(device)
            target = batch.target.to(device)
            ref_context = causal_training_moments.build_context(context, batch.origins)

            optimizer_q.zero_grad(set_to_none=True)
            loss_q = gaussian_nll(challenger(history, context), target)
            loss_q.backward()
            optimizer_q.step()

            optimizer_r.zero_grad(set_to_none=True)
            loss_r = gaussian_nll(reference(None, ref_context), target)
            loss_r.backward()
            optimizer_r.step()

    metrics, differences = evaluate_pair(
        challenger,
        reference,
        series,
        lookback=lookback,
        horizon=horizon,
        device=device,
        batch_size=batch_size,
        max_batches=max_batches,
    )
    frozen_differences = torch.cat(
        (differences["d_f"].abs(), differences["d_v"].abs())
    )
    preliminary_bound = max(
        float(torch.quantile(frozen_differences, clipping_quantile).item()),
        1e-6,
    )
    calibration_steps = (
        None if max_batches is None else max(1, int(max_batches) * int(batch_size))
    )
    online_differences = _online_validation_differences(
        challenger,
        reference,
        series,
        lookback=lookback,
        horizon=horizon,
        device=device,
        preliminary_bound=preliminary_bound,
        learning_rate=calibration_learning_rate,
        update_steps=calibration_update_steps,
        buffer_size=calibration_buffer_size,
        max_steps=calibration_steps,
    )
    clip_bound = max(
        float(torch.quantile(online_differences.abs(), clipping_quantile).item()),
        1e-6,
    )
    calibration = {
        "clip_bound": clip_bound,
        "utility_margin_f": 0.0,
        "utility_margin_v": 0.0,
        "clipping_quantile": float(clipping_quantile),
    }
    return PretrainResult(
        challenger=challenger,
        reference=reference,
        model_kwargs=model_kwargs,
        reference_kwargs=reference_kwargs,
        calibration=calibration,
        metrics=metrics,
    )


@torch.no_grad()
def evaluate_pair(
    challenger: torch.nn.Module,
    reference: torch.nn.Module,
    series: LoadedSeries,
    *,
    lookback: int,
    horizon: int,
    device: torch.device | str,
    batch_size: int = 64,
    max_batches: int | None = None,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    device = torch.device(device)
    validation = CausalWindowDataset(series, "val", lookback, horizon)
    if len(validation) == 0:
        raise ValueError("validation split is too short for the requested window")
    reference_builder = ContextOnlyReferenceBuilder()
    revealed_training = series.values[: series.boundaries.train_end].to(device)
    generator = torch.Generator().manual_seed(0)
    nll_q: list[torch.Tensor] = []
    nll_r: list[torch.Tensor] = []
    crps_q: list[torch.Tensor] = []
    timestamp_d_f: dict[int, list[float]] = defaultdict(list)
    challenger.eval()
    reference.eval()
    for batch in _batches(
        validation,
        batch_size,
        shuffle=False,
        generator=generator,
        max_batches=max_batches,
    ):
        history = batch.history.to(device)
        context = batch.context.to(device)
        target = batch.target.to(device)
        ref_context = _reference_context(reference_builder, context, revealed_training)
        pred_q: ForecastDistribution = challenger(history, context)
        pred_r: ForecastDistribution = reference(None, ref_context)
        score_q = gaussian_nll(pred_q, target, reduction="batchmean")
        score_r = gaussian_nll(pred_r, target, reduction="batchmean")
        nll_q.append(score_q.cpu())
        nll_r.append(score_r.cpu())
        crps_q.append(gaussian_crps(pred_q, target, reduction="batchmean").cpu())
        coordinate_q = gaussian_nll(pred_q, target, reduction="none").mean(dim=-1)
        coordinate_r = gaussian_nll(pred_r, target, reduction="none").mean(dim=-1)
        coordinate_d_f = (coordinate_r - coordinate_q).detach().cpu()
        for times, values in zip(batch.target_times, coordinate_d_f):
            for timestamp, value in zip(times.tolist(), values.tolist()):
                timestamp_d_f[int(timestamp)].append(float(value))
    scores_q = torch.cat(nll_q)
    scores_r = torch.cat(nll_r)
    robust_q = torch.cat(crps_q)
    d_f = torch.tensor(
        [
            sum(timestamp_d_f[timestamp]) / len(timestamp_d_f[timestamp])
            for timestamp in sorted(timestamp_d_f)
        ],
        dtype=torch.float32,
    )
    differences = {"d_f": d_f, "d_v": torch.zeros_like(d_f)}
    metrics = {
        "val_nll_q": float(scores_q.mean()),
        "val_nll_r": float(scores_r.mean()),
        "val_crps_q": float(robust_q.mean()),
        "val_forecastability_gap": float(differences["d_f"].mean()),
    }
    return metrics, differences


def _online_validation_differences(
    challenger: torch.nn.Module,
    reference: torch.nn.Module,
    series: LoadedSeries,
    *,
    lookback: int,
    horizon: int,
    device: torch.device | str,
    preliminary_bound: float,
    learning_rate: float,
    update_steps: int,
    buffer_size: int,
    max_steps: int | None,
) -> torch.Tensor:
    """Collect the exact timestamp-level evidence statistic on validation."""

    from experiment import run_heart_stream

    result = run_heart_stream(
        challenger=deepcopy(challenger),
        reference=deepcopy(reference),
        series=series,
        lookback=lookback,
        horizon=horizon,
        calibration={
            "clip_bound": preliminary_bound,
            "utility_margin_f": 0.0,
            "utility_margin_v": 0.0,
            "clipping_quantile": 0.995,
        },
        device=device,
        learning_rate=learning_rate,
        update_steps=update_steps,
        buffer_size=buffer_size,
        max_steps=max_steps,
        split="val",
    )
    values = [
        abs(float(value))
        for event in result["events"]
        for value in (event["d_f"], event["d_v"])
        if value is not None
    ]
    if not values:
        raise ValueError("validation stream produced no revealed score differences")
    return torch.tensor(values, dtype=torch.float32)


def save_checkpoint(
    path: str | Path,
    result: PretrainResult,
    *,
    dataset_name: str,
    model_name: str,
    lookback: int,
    horizon: int,
    columns: tuple[str, ...],
    seed: int | None = None,
    dataset_fingerprint: str | None = None,
    config_fingerprint: str | None = None,
    training_config: Mapping[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fingerprints: dict[str, str] = {}
    if dataset_fingerprint is not None:
        fingerprints["dataset"] = _validate_fingerprint(
            dataset_fingerprint, "dataset_fingerprint"
        )
    if config_fingerprint is not None:
        fingerprints["config"] = _validate_fingerprint(
            config_fingerprint, "config_fingerprint"
        )
    normalized_training_config = (
        {"metadata_available": False}
        if training_config is None
        else {**dict(training_config), "metadata_available": True}
    )
    _validate_flat_metadata(normalized_training_config, "training_config")
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "dataset": dataset_name,
            "model": model_name,
            "lookback": lookback,
            "horizon": horizon,
            "columns": list(columns),
            "seed": seed,
            "fingerprints": fingerprints,
            "training_config": normalized_training_config,
            "provenance": {
                "python": platform.python_version(),
                # PyTorch exposes TorchVersion (a str subclass) in recent releases;
                # normalize it so weights_only checkpoint loading stays allowlist-free.
                "torch": str(torch.__version__),
                "cuda_available": torch.cuda.is_available(),
                "tafas_commit": "139bf980671da4daad728a0fc21d8df508b9203d",
                "tslib_commit": "4e938a1767106324dd753b2a44832bf870a0252e",
            },
            "model_kwargs": result.model_kwargs,
            "reference_kwargs": result.reference_kwargs,
            "reference_type": "matched_backbone",
            "challenger_state": result.challenger.state_dict(),
            "reference_state": result.reference.state_dict(),
            "calibration": result.calibration,
            "metrics": result.metrics,
        },
        path,
    )
    return path


def load_checkpoint(
    path: str | Path,
    *,
    model_name: str | None = None,
    device: torch.device | str,
    expected_dataset_fingerprint: str | None = None,
    expected_config_fingerprint: str | None = None,
    max_file_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
    max_tensor_bytes: int = DEFAULT_MAX_CHECKPOINT_TENSOR_BYTES,
    max_parameters: int = DEFAULT_MAX_MODEL_PARAMETERS,
) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any]]:
    max_file_bytes = _strict_int(
        max_file_bytes,
        "max_file_bytes",
        minimum=1,
        maximum=2**63 - 1,
    )
    max_tensor_bytes = _strict_int(
        max_tensor_bytes,
        "max_tensor_bytes",
        minimum=1,
        maximum=2**63 - 1,
    )
    max_parameters = _strict_int(
        max_parameters,
        "max_parameters",
        minimum=1,
        maximum=2**63 - 1,
    )
    checkpoint_path = Path(path)
    _validate_checkpoint_container(
        checkpoint_path,
        max_file_bytes=max_file_bytes,
        max_uncompressed_bytes=min(
            max_file_bytes, max_tensor_bytes + 16 * 1024 * 1024
        ),
    )
    # First unpickle into fake CPU tensors: their shapes and logical storage
    # sizes are visible, but malicious tensor metadata cannot allocate the
    # claimed backing storage. Only after this complete schema/architecture
    # preflight do we permit a real CPU materialization.
    with FakeTensorMode():
        preflight = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    _validate_checkpoint_payload(
        preflight,
        resolved_model_name=model_name,
        expected_dataset_fingerprint=expected_dataset_fingerprint,
        expected_config_fingerprint=expected_config_fingerprint,
        max_tensor_bytes=max_tensor_bytes,
        max_parameters=max_parameters,
    )
    del preflight

    # The real load is still forced onto CPU and revalidated to close the gap
    # between the preflight and model construction (including file replacement
    # or malformed storage aliasing).
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    payload = _validate_checkpoint_payload(
        loaded,
        resolved_model_name=model_name,
        expected_dataset_fingerprint=expected_dataset_fingerprint,
        expected_config_fingerprint=expected_config_fingerprint,
        max_tensor_bytes=max_tensor_bytes,
        max_parameters=max_parameters,
    )
    device = torch.device(device)
    resolved_name = str(payload["model"] if model_name is None else model_name)
    challenger = build_forecaster(resolved_name, **payload["model_kwargs"])
    if payload.get("reference_type") == "matched_backbone":
        reference = MatchedReferenceForecaster(
            challenger, **payload["reference_kwargs"]
        )
    else:
        reference = ReferenceForecaster(**payload["reference_kwargs"])
    challenger.load_state_dict(payload["challenger_state"], strict=True)
    reference.load_state_dict(payload["reference_state"], strict=True)
    challenger.to(device)
    reference.to(device)
    return challenger, reference, payload
