"""Metrics for HEART's four-way online action decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor


DEFAULT_ACTIONS = ("trust", "revise", "abstain", "monitor")
_ALIASES = {
    "widen": "abstain",
    "abstain/widen": "abstain",
    "abstain_or_widen": "abstain",
}


@dataclass(frozen=True)
class PerActionMetrics:
    precision: float
    recall: float
    f1: float
    support: int
    predicted: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class ActionMetrics:
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    switch_rate: float
    n: int
    labels: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    per_action: Mapping[str, PerActionMetrics]

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["labels"] = list(self.labels)
        result["confusion_matrix"] = [list(row) for row in self.confusion_matrix]
        return result


def _normalize_action(action: object) -> str:
    if isinstance(action, Enum):
        action = action.value
    if isinstance(action, Tensor):
        if action.numel() != 1:
            raise ValueError("each action tensor must be scalar")
        action = action.detach().cpu().item()
    value = str(action).strip().lower().replace("-", "_").replace(" ", "_")
    return _ALIASES.get(value, value)


def _action_list(actions: Iterable[object] | Tensor) -> list[str]:
    if isinstance(actions, Tensor):
        if actions.ndim == 0:
            actions = actions.reshape(1)
        return [_normalize_action(value) for value in actions.detach().cpu().flatten()]
    return [_normalize_action(value) for value in actions]


def _paired_actions(
    expected: Iterable[object] | Tensor,
    predicted: Iterable[object] | Tensor,
) -> tuple[list[str], list[str]]:
    expected_values = _action_list(expected)
    predicted_values = _action_list(predicted)
    if len(expected_values) != len(predicted_values):
        raise ValueError("expected and predicted actions must have equal length")
    if not expected_values:
        raise ValueError("action sequences cannot be empty")
    return expected_values, predicted_values


def _labels_for(
    expected: Sequence[str],
    predicted: Sequence[str],
    labels: Iterable[object] | None,
) -> tuple[str, ...]:
    if labels is None:
        observed = set(expected) | set(predicted)
        ordered = [label for label in DEFAULT_ACTIONS if label in observed]
        ordered.extend(sorted(observed - set(ordered)))
        return tuple(ordered)
    normalized = tuple(_normalize_action(label) for label in labels)
    if not normalized:
        raise ValueError("labels cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("labels must be unique after normalization")
    unknown = (set(expected) | set(predicted)) - set(normalized)
    if unknown:
        raise ValueError(f"actions are absent from labels: {sorted(unknown)!r}")
    return normalized


def action_accuracy(
    expected: Iterable[object] | Tensor,
    predicted: Iterable[object] | Tensor,
) -> float:
    expected_values, predicted_values = _paired_actions(expected, predicted)
    correct = sum(left == right for left, right in zip(expected_values, predicted_values))
    return correct / len(expected_values)


def confusion_matrix(
    expected: Iterable[object] | Tensor,
    predicted: Iterable[object] | Tensor,
    *,
    labels: Iterable[object] | None = None,
) -> tuple[Tensor, tuple[str, ...]]:
    """Return a row-expected, column-predicted integer confusion matrix."""

    expected_values, predicted_values = _paired_actions(expected, predicted)
    normalized_labels = _labels_for(expected_values, predicted_values, labels)
    indices = {label: index for index, label in enumerate(normalized_labels)}
    matrix = torch.zeros(
        (len(normalized_labels), len(normalized_labels)), dtype=torch.int64
    )
    for true_action, predicted_action in zip(expected_values, predicted_values):
        matrix[indices[true_action], indices[predicted_action]] += 1
    return matrix, normalized_labels


def per_action_metrics(
    expected: Iterable[object] | Tensor,
    predicted: Iterable[object] | Tensor,
    *,
    labels: Iterable[object] | None = None,
) -> dict[str, PerActionMetrics]:
    matrix, normalized_labels = confusion_matrix(expected, predicted, labels=labels)
    result: dict[str, PerActionMetrics] = {}
    for index, label in enumerate(normalized_labels):
        true_positive = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = PerActionMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
            predicted=predicted_count,
        )
    return result


def action_switch_rate(actions: Iterable[object] | Tensor) -> float:
    values = _action_list(actions)
    if not values:
        raise ValueError("actions cannot be empty")
    if len(values) == 1:
        return 0.0
    switches = sum(left != right for left, right in zip(values[:-1], values[1:]))
    return switches / (len(values) - 1)


def action_rate(actions: Iterable[object] | Tensor, action: object) -> float:
    values = _action_list(actions)
    if not values:
        raise ValueError("actions cannot be empty")
    target = _normalize_action(action)
    return sum(value == target for value in values) / len(values)


def compute_action_metrics(
    expected: Iterable[object] | Tensor,
    predicted: Iterable[object] | Tensor,
    *,
    labels: Iterable[object] | None = None,
) -> ActionMetrics:
    expected_values, predicted_values = _paired_actions(expected, predicted)
    matrix, normalized_labels = confusion_matrix(
        expected_values, predicted_values, labels=labels
    )
    per_class = per_action_metrics(
        expected_values, predicted_values, labels=normalized_labels
    )
    active = [metrics for metrics in per_class.values() if metrics.support > 0]
    if not active:
        raise ValueError("at least one expected action is required")
    macro_precision = sum(item.precision for item in active) / len(active)
    macro_recall = sum(item.recall for item in active) / len(active)
    macro_f1 = sum(item.f1 for item in active) / len(active)
    return ActionMetrics(
        accuracy=action_accuracy(expected_values, predicted_values),
        balanced_accuracy=macro_recall,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        switch_rate=action_switch_rate(predicted_values),
        n=len(expected_values),
        labels=normalized_labels,
        confusion_matrix=tuple(
            tuple(int(value) for value in row) for row in matrix.tolist()
        ),
        per_action=per_class,
    )


def expected_action_for_regime(regime: object) -> str:
    """Map controlled-regime labels to their intended HEART action."""

    value = _normalize_action(regime)
    mapping = {
        "stable": "trust",
        "trust": "trust",
        "shift": "revise",
        "regime_shift": "revise",
        "revise": "revise",
        "innovation_burst": "abstain",
        "history_destruction": "abstain",
        "abstain": "abstain",
        "transient": "abstain",
        "missing_block": "monitor",
        "monitor": "monitor",
    }
    if value not in mapping:
        raise ValueError(
            f"regime {regime!r} does not imply one unambiguous HEART action"
        )
    return mapping[value]


accuracy = action_accuracy
switch_rate = action_switch_rate
summarize_actions = compute_action_metrics


__all__ = [
    "ActionMetrics",
    "DEFAULT_ACTIONS",
    "PerActionMetrics",
    "accuracy",
    "action_accuracy",
    "action_rate",
    "action_switch_rate",
    "compute_action_metrics",
    "confusion_matrix",
    "expected_action_for_regime",
    "per_action_metrics",
    "summarize_actions",
    "switch_rate",
]
