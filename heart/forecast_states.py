"""The three matched forecasting states used by HEART."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import torch
from torch import nn

if TYPE_CHECKING:
    from models.distribution import ForecastDistribution
    from models.probabilistic_base import ProbabilisticForecaster


def _clone_state_dict(module: nn.Module) -> OrderedDict[str, torch.Tensor]:
    """Return a snapshot that cannot alias live model parameters or buffers."""

    snapshot = deepcopy(module.state_dict())
    for name, value in snapshot.items():
        snapshot[name] = value.detach().clone()
    return snapshot


def _clone_state_dict_to_cpu(module: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, value.detach().cpu().clone())
        for name, value in module.state_dict().items()
    )


@dataclass(frozen=True)
class ForecastTriplet:
    """Distributions issued by deployed, challenger, and reference states."""

    deployed: "ForecastDistribution"
    challenger: "ForecastDistribution"
    reference: "ForecastDistribution"

    @property
    def p(self) -> "ForecastDistribution":
        return self.deployed

    @property
    def q(self) -> "ForecastDistribution":
        return self.challenger

    @property
    def r(self) -> "ForecastDistribution":
        return self.reference

    def detach(self) -> "ForecastTriplet":
        return ForecastTriplet(
            deployed=self.deployed.detach(),
            challenger=self.challenger.detach(),
            reference=self.reference.detach(),
        )


@dataclass(frozen=True)
class _DeployedTransactionSnapshot:
    state: OrderedDict[str, torch.Tensor]
    revision_count: int


class ForecastStates(nn.Module):
    """Own p/q/r while exposing only an explicit q-to-p revision operation.

    The online optimizer is intentionally given q and r parameters only.  The
    deployed state p therefore remains frozen between calls to :meth:`revise`.
    """

    def __init__(
        self,
        deployed: "ProbabilisticForecaster",
        challenger: "ProbabilisticForecaster",
        reference: "ProbabilisticForecaster",
    ) -> None:
        super().__init__()
        if deployed is challenger or deployed is reference or challenger is reference:
            raise ValueError("deployed, challenger, and reference must be distinct modules")
        self._deployed = deployed
        self._challenger = challenger
        self._reference = reference
        self._revision_count = 0
        self.freeze_deployed()

    @classmethod
    def from_pretrained(
        cls,
        forecaster: "ProbabilisticForecaster",
        reference: "ProbabilisticForecaster | None" = None,
    ) -> "ForecastStates":
        """Create independent p and q copies from one pretrained forecaster."""

        if reference is None:
            raise ValueError(
                "a context-only reference forecaster is required; "
                "a history-dependent backbone cannot serve as r"
            )
        deployed = deepcopy(forecaster)
        challenger = deepcopy(forecaster)
        return cls(deployed, challenger, reference)

    @property
    def deployed(self) -> "ProbabilisticForecaster":
        return self._deployed

    @property
    def challenger(self) -> "ProbabilisticForecaster":
        return self._challenger

    @property
    def reference(self) -> "ProbabilisticForecaster":
        return self._reference

    @property
    def revision_count(self) -> int:
        return self._revision_count

    def freeze_deployed(self) -> None:
        self._deployed.requires_grad_(False)
        self._deployed.eval()

    def challenger_snapshot(self) -> OrderedDict[str, torch.Tensor]:
        return _clone_state_dict(self._challenger)

    def deployed_snapshot(self) -> OrderedDict[str, torch.Tensor]:
        return _clone_state_dict(self._deployed)

    def deployed_transaction_snapshot(self) -> _DeployedTransactionSnapshot:
        return _DeployedTransactionSnapshot(
            state=_clone_state_dict_to_cpu(self._deployed),
            revision_count=self._revision_count,
        )

    @torch.no_grad()
    def restore_deployed_transaction_snapshot(
        self, snapshot: _DeployedTransactionSnapshot
    ) -> None:
        if not isinstance(snapshot, _DeployedTransactionSnapshot):
            raise TypeError("snapshot was not created by ForecastStates")
        self._deployed.load_state_dict(snapshot.state, strict=True)
        self._revision_count = snapshot.revision_count
        self.freeze_deployed()

    @torch.no_grad()
    def revise(self, snapshot: Mapping[str, torch.Tensor] | None = None) -> None:
        """Atomically replace p with a detached snapshot of q."""

        state = self.challenger_snapshot() if snapshot is None else OrderedDict(
            (name, value.detach().clone()) for name, value in snapshot.items()
        )
        # ``load_state_dict`` may copy early entries before reporting a later
        # mismatch.  Validate against a disposable module first so p remains
        # all-old or all-new when a malformed snapshot is supplied.
        candidate = deepcopy(self._deployed)
        candidate.load_state_dict(state, strict=True)
        self._deployed.load_state_dict(_clone_state_dict(candidate), strict=True)
        self.freeze_deployed()
        self._revision_count += 1

    @torch.no_grad()
    def predict(
        self,
        history: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        reference_context: torch.Tensor | None = None,
    ) -> ForecastTriplet:
        ref_context = context if reference_context is None else reference_context
        return ForecastTriplet(
            deployed=self._deployed.predict_dist(history, context),
            challenger=self._challenger.predict_dist(history, context),
            reference=self._reference.predict_dist(None, ref_context),
        )

    def train(self, mode: bool = True) -> "ForecastStates":
        """Keep p in evaluation mode even while q/r are trained online."""

        self.training = mode
        self._challenger.train(mode)
        self._reference.train(mode)
        self.freeze_deployed()
        return self

    def extra_repr(self) -> str:
        return f"revisions={self._revision_count}"


ThreeForecastStates = ForecastStates
