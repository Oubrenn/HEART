"""Controlled synthetic streams for HEART mechanism validation."""

from .matched_error_pair import (
    MatchedErrorPair,
    MatchedErrorPairGenerator,
    generate_matched_error_pair,
    matched_error_pair,
)
from .regimes import (
    ARRegimeSchedule,
    Regime,
    SyntheticStream,
    build_ar_regime,
    make_ar_schedule,
    normalize_regime,
)
from .switch_ar import SwitchAR, generate_switch_ar
from .switch_var import SwitchVAR, VARRegimeSchedule, generate_switch_var

__all__ = [
    "ARRegimeSchedule",
    "MatchedErrorPair",
    "MatchedErrorPairGenerator",
    "Regime",
    "SwitchAR",
    "SwitchVAR",
    "SyntheticStream",
    "VARRegimeSchedule",
    "build_ar_regime",
    "generate_matched_error_pair",
    "generate_switch_ar",
    "generate_switch_var",
    "make_ar_schedule",
    "matched_error_pair",
    "normalize_regime",
]
