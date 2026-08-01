"""YAML composition helpers for HEART experiments."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parent


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected a YAML mapping: {path}")
    return value


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def to_namespace(value: Any) -> Any:
    if isinstance(value, Mapping):
        return SimpleNamespace(**{key: to_namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [to_namespace(item) for item in value]
    return value


def load_experiment_config(
    dataset: str,
    model: str = "pdlinear",
    heart_path: str | Path = ROOT / "configs" / "heart.yaml",
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    dataset_path = Path(dataset)
    if not dataset_path.exists():
        dataset_path = ROOT / "configs" / "datasets" / f"{dataset}.yaml"
    model_path = Path(model)
    if not model_path.exists():
        model_path = ROOT / "configs" / "models" / f"{model}.yaml"
    config = read_yaml(heart_path)
    config["dataset"] = read_yaml(dataset_path)
    config["model_config"] = read_yaml(model_path)
    if overrides:
        config = deep_merge(config, overrides)
    return config

