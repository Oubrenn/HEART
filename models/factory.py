"""Factory for HEART probabilistic forecasters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .probabilistic_base import ProbabilisticForecaster
from .probabilistic_dlinear import ProbabilisticDLinear
from .probabilistic_itransformer import ProbabilisticITransformer
from .probabilistic_patchtst import ProbabilisticPatchTST
from .reference_forecaster import ReferenceForecaster


MODEL_REGISTRY: dict[str, type[ProbabilisticForecaster]] = {
    "dlinear": ProbabilisticDLinear,
    "pdlinear": ProbabilisticDLinear,
    "prob_dlinear": ProbabilisticDLinear,
    "probabilistic_dlinear": ProbabilisticDLinear,
    "itransformer": ProbabilisticITransformer,
    "pitransformer": ProbabilisticITransformer,
    "prob_itransformer": ProbabilisticITransformer,
    "probabilistic_itransformer": ProbabilisticITransformer,
    "patchtst": ProbabilisticPatchTST,
    "ppatchtst": ProbabilisticPatchTST,
    "prob_patchtst": ProbabilisticPatchTST,
    "probabilistic_patchtst": ProbabilisticPatchTST,
    "reference": ReferenceForecaster,
    "reference_forecaster": ReferenceForecaster,
}


def build_forecaster(
    model: str | Mapping[str, Any], **kwargs: Any
) -> ProbabilisticForecaster:
    """Build a forecaster from a registry name or a flat configuration mapping.

    Mapping inputs may identify the model with ``name``, ``type``, ``model``, or
    ``backbone``. Explicit keyword arguments override mapping values.
    """

    if isinstance(model, Mapping):
        config = dict(model)
        name = None
        for key in ("name", "type", "model", "backbone"):
            candidate = config.pop(key, None)
            if candidate is not None:
                name = candidate
                break
        if name is None:
            raise KeyError(
                "model configuration requires one of: name, type, model, backbone"
            )
        config.update(kwargs)
        kwargs = config
    else:
        name = model

    if not isinstance(name, str):
        raise TypeError("model name must be a string")
    normalized_name = name.strip().lower().replace("-", "_")
    try:
        model_class = MODEL_REGISTRY[normalized_name]
    except KeyError as exc:
        choices = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"unknown forecaster {name!r}; available names: {choices}") from exc
    return model_class(**kwargs)


create_forecaster = build_forecaster
