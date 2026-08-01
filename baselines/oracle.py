"""Synthetic-only oracle action selector."""

from __future__ import annotations

from heart.action_policy import HeartAction


class SyntheticOraclePolicy:
    """Select the known correct p/q/r state from a controlled regime label."""

    def action(self, regime: str | int) -> HeartAction:
        if isinstance(regime, int):
            return {
                0: HeartAction.TRUST,
                1: HeartAction.REVISE,
                2: HeartAction.ABSTAIN,
                3: HeartAction.ABSTAIN,
            }[regime]
        normalized = str(regime).lower()
        if normalized in {"trust", "stable"}:
            return HeartAction.TRUST
        if normalized in {"revise", "shift"}:
            return HeartAction.REVISE
        if normalized in {"abstain", "transient", "history_destruction"}:
            return HeartAction.ABSTAIN
        raise ValueError(f"unknown synthetic oracle regime: {regime!r}")

    def select(self, regime: str | int, forecasts: object) -> object:
        action = self.action(regime)
        if action is HeartAction.REVISE:
            return forecasts.q
        if action is HeartAction.ABSTAIN:
            return forecasts.r
        return forecasts.p


Oracle = SyntheticOraclePolicy

