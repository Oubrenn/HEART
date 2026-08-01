"""Online forecasting baselines sharing HEART's causal reveal protocol."""

from .adwin_update import ADWINUpdateBaseline
from .continuous_update import ContinuousUpdateBaseline
from .frozen import FrozenBaseline
from .loss_threshold import LossThresholdBaseline
from .oracle import SyntheticOraclePolicy
from .periodic_update import PeriodicUpdateBaseline
from .tafas_wrapper import TAFASBaseline
from .two_forecast import TwoForecastBaseline
from .uncertainty_only import UncertaintyOnlyBaseline


def build_baseline(name, model, **kwargs):
    normalized = str(name).lower().replace("-", "_")
    registry = {
        "frozen": FrozenBaseline,
        "continuous": ContinuousUpdateBaseline,
        "continuous_update": ContinuousUpdateBaseline,
        "periodic": PeriodicUpdateBaseline,
        "periodic_update": PeriodicUpdateBaseline,
        "loss_threshold": LossThresholdBaseline,
        "adwin": ADWINUpdateBaseline,
        "adwin_update": ADWINUpdateBaseline,
        "uncertainty": UncertaintyOnlyBaseline,
        "uncertainty_only": UncertaintyOnlyBaseline,
        "two_forecast": TwoForecastBaseline,
        "tafas": TAFASBaseline,
    }
    if normalized not in registry:
        raise ValueError(f"unknown baseline {name!r}")
    return registry[normalized](model, **kwargs)


__all__ = [
    "ADWINUpdateBaseline",
    "ContinuousUpdateBaseline",
    "FrozenBaseline",
    "LossThresholdBaseline",
    "PeriodicUpdateBaseline",
    "SyntheticOraclePolicy",
    "TAFASBaseline",
    "TwoForecastBaseline",
    "UncertaintyOnlyBaseline",
    "build_baseline",
]
