"""Deterministic HEART action policy over sequential evidence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .forecast_states import ForecastTriplet
    from .sequential_evidence import EvidenceSummary, SequentialEvidence

from .sequential_evidence import EvidenceConclusion


class HeartAction(str, Enum):
    TRUST = "trust"
    REVISE = "revise"
    ABSTAIN = "abstain"
    MONITOR = "monitor"


@dataclass(frozen=True)
class ActionOutput:
    action: HeartAction
    distribution: object
    widened: bool = False


class HeartActionPolicy:
    def __init__(self, widen_factor: float = 1.0) -> None:
        if widen_factor < 1.0:
            raise ValueError("widen_factor must be at least one")
        self.widen_factor = float(widen_factor)

    def decide(
        self, evidence: "EvidenceSummary | SequentialEvidence"
    ) -> HeartAction:
        summary = evidence.summary() if hasattr(evidence, "summary") else evidence
        forecastability = EvidenceConclusion(summary.forecastability)
        validity = EvidenceConclusion(summary.validity)

        if forecastability is EvidenceConclusion.BELOW_MARGIN:
            return HeartAction.ABSTAIN
        if forecastability is not EvidenceConclusion.POSITIVE:
            return HeartAction.MONITOR
        if validity is EvidenceConclusion.POSITIVE:
            return HeartAction.REVISE
        if validity is EvidenceConclusion.BELOW_MARGIN:
            return HeartAction.TRUST
        return HeartAction.MONITOR

    def select(
        self,
        action: HeartAction | str,
        forecasts: "ForecastTriplet",
    ) -> ActionOutput:
        action = HeartAction(action)
        if action is HeartAction.REVISE:
            return ActionOutput(action, forecasts.challenger)
        if action is HeartAction.ABSTAIN:
            distribution = forecasts.reference
            if self.widen_factor > 1.0:
                distribution_type = type(distribution)
                distribution = distribution_type(
                    mean=distribution.mean,
                    scale=distribution.scale * self.widen_factor,
                )
                return ActionOutput(action, distribution, widened=True)
            return ActionOutput(action, distribution)
        return ActionOutput(action, forecasts.deployed)


Action = HeartAction
ActionPolicy = HeartActionPolicy
