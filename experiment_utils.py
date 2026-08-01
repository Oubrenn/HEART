"""Small runtime utilities shared by experiment entry points."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


def config_fingerprint(config: Any) -> str:
    """Return a deterministic SHA-256 digest for JSON-compatible config data."""

    canonical = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def checkpoint_config_snapshot(
    config: Mapping[str, Any], dataset_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the effective, path-independent model/data protocol config."""

    dataset_protocol = {
        key: value
        for key, value in dataset_config.items()
        if key not in {"file", "file_aliases"}
    }
    return {
        "dataset": dataset_protocol,
        "model_config": config["model_config"],
        "online": config["online"],
        "evidence": config["evidence"],
        "action": config["action"],
    }


def training_metadata_complete(metadata: object) -> bool:
    """Return whether a checkpoint records an uncapped offline training run."""

    if not isinstance(metadata, Mapping) or metadata.get("metadata_available") is False:
        return False
    required = {"epochs", "batch_size", "learning_rate", "max_batches"}
    if not required.issubset(metadata):
        return False
    epochs = metadata["epochs"]
    batch_size = metadata["batch_size"]
    learning_rate = metadata["learning_rate"]
    if type(epochs) is not int or epochs <= 0:
        return False
    if type(batch_size) is not int or batch_size <= 0:
        return False
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        return False
    return metadata["max_batches"] is None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def save_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
    return path


def tensor_to_float(value: torch.Tensor | float) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    return float(value)
