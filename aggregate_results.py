"""Aggregate JSON experiment outputs with stream-level bootstrap intervals."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from evaluation.bootstrap import bootstrap_interval


GROUP_FIELDS = (
    "dataset",
    "data_fingerprint",
    "model",
    "config_fingerprint",
    "method",
    "lookback",
    "horizon",
    "generator",
    "regime",
    "intervention",
    "strength",
    "duration",
    "start_offset",
    "intervention_params",
    "complete_run",
    "training_complete",
    "max_steps",
    "expected_events",
    "method_params",
    "experiment_config",
)

STRUCTURED_GROUP_FIELDS = {
    "intervention_params",
    "method_params",
    "experiment_config",
}
TOP_LEVEL_SCALAR_METRICS = {
    "decision_coverage",
    "events_processed",
    "scored_coordinates",
    "revision_count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="JSON files or directories")
    parser.add_argument("--output", default="results/aggregate.json")
    parser.add_argument("--csv")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="include partial or legacy runs in separately identified groups",
    )
    return parser.parse_args()


def _paths(inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            paths.extend(path.rglob("*.json"))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    return sorted(set(paths))


def _runs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    runs = payload.get("runs")
    if isinstance(runs, list):
        return [run for run in runs if isinstance(run, dict)]
    if isinstance(payload.get("metrics"), dict):
        return [payload]
    # Aggregate summaries and unrelated JSON files are not experiment runs.
    return []


def _run_value(
    run: dict[str, Any], payload: dict[str, Any], field: str, default: Any = None
) -> Any:
    return run.get(field, payload.get(field, default))


def _is_complete(run: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Require internally consistent completeness metadata for paper results."""

    if _run_value(run, payload, "complete_run") is not True:
        return False
    if _run_value(run, payload, "training_complete") is not True:
        return False
    if _run_value(run, payload, "max_steps") is not None:
        return False
    config_digest = _run_value(run, payload, "config_fingerprint")
    if (
        not isinstance(config_digest, str)
        or len(config_digest) != 64
        or any(character not in "0123456789abcdef" for character in config_digest)
    ):
        return False
    if _run_value(run, payload, "generator") is None:
        data_digest = _run_value(run, payload, "data_fingerprint")
        if (
            not isinstance(data_digest, str)
            or len(data_digest) != 64
            or any(character not in "0123456789abcdef" for character in data_digest)
        ):
            return False
    events_processed = _run_value(run, payload, "events_processed")
    expected_events = _run_value(run, payload, "expected_events")
    if isinstance(events_processed, bool) or isinstance(expected_events, bool):
        return False
    if not isinstance(events_processed, int) or not isinstance(expected_events, int):
        return False
    if events_processed < 0 or expected_events <= 0 or events_processed != expected_events:
        return False
    events = run.get("events")
    if isinstance(events, list) and len(events) != events_processed:
        return False
    scored = _run_value(run, payload, "scored_coordinates")
    metric_scored = run.get("metrics", {}).get("scored_coordinates")
    if (
        scored is None
        or isinstance(scored, bool)
        or not isinstance(scored, int)
        or scored < 0
    ):
        return False
    if metric_scored is not None and metric_scored != scored:
        return False
    return True


def _canonical_group_value(value: Any) -> str:
    if value is None:
        value = {}
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _identity_fields(identity: tuple[Any, ...]) -> dict[str, Any]:
    fields = dict(zip(GROUP_FIELDS, identity))
    for name in STRUCTURED_GROUP_FIELDS:
        fields[name] = json.loads(fields[name])
    return fields


def _run_metrics(run: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for name, value in run.get("metrics", {}).items():
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            metrics[name] = float(value)

    for name, value in run.items():
        is_summary_scalar = (
            name in TOP_LEVEL_SCALAR_METRICS
            or name.endswith("_accuracy")
            or name == "oracle_action_accuracy_non_monitor"
            or name.endswith("_rate")
        )
        if (
            is_summary_scalar
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            metrics[name] = float(value)

    rates = run.get("action_rates")
    if not isinstance(rates, dict):
        actions = run.get("actions", {})
        if isinstance(actions, dict):
            denominator = run.get("events_processed")
            if not isinstance(denominator, (int, float)) or denominator <= 0:
                denominator = sum(
                    float(value)
                    for value in actions.values()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                )
            rates = (
                {}
                if denominator <= 0
                else {
                    name: float(value) / float(denominator)
                    for name, value in actions.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
            )
    if isinstance(rates, dict):
        for action, value in rates.items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                normalized = str(action).lower().replace("-", "_").replace(" ", "_")
                metrics[f"{normalized}_rate"] = float(value)

    def add_nested(prefix: str, value: Any) -> None:
        if not isinstance(value, dict):
            return
        for name, item in value.items():
            key = f"{prefix}.{name}"
            if (
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
            ):
                metrics[key] = float(item)
            elif isinstance(item, dict):
                add_nested(key, item)

    for section in ("action_metrics", "delay_metrics", "selective_metrics"):
        add_nested(section, run.get(section))
    return metrics


def _identity(
    run: dict[str, Any], payload: dict[str, Any]
) -> tuple[Any, ...] | None:
    values: list[Any] = []
    for field in GROUP_FIELDS:
        default = "heart" if field == "method" else None
        value = _run_value(run, payload, field, default)
        if field in STRUCTURED_GROUP_FIELDS:
            value = _canonical_group_value(value)
        values.append(value)
    if (
        _run_value(run, payload, "dataset") is None
        or _run_value(run, payload, "model") is None
    ):
        return None
    return tuple(values)


def main() -> None:
    args = parse_args()
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    source_files = _paths(args.inputs)
    experiment_files: list[Path] = []
    excluded_partial_runs = 0
    output_path = Path(args.output).resolve()
    for path in source_files:
        if path.resolve() == output_path:
            continue
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        runs = _runs(payload)
        if not runs:
            continue
        accepted = False
        for run in runs:
            identity = _identity(run, payload)
            if identity is None:
                continue
            if not args.include_partial and not _is_complete(run, payload):
                excluded_partial_runs += 1
                continue
            grouped[identity].append(run)
            accepted = True
        if accepted:
            experiment_files.append(path)

    summaries: list[dict[str, Any]] = []
    ordered_groups = sorted(
        grouped.items(),
        key=lambda item: tuple("" if value is None else str(value) for value in item[0]),
    )
    for identity, runs in ordered_groups:
        run_metrics = [_run_metrics(run) for run in runs]
        metric_names = sorted(
            {
                name
                for metrics in run_metrics
                for name in metrics
            }
        )
        metrics: dict[str, Any] = {}
        for name in metric_names:
            values = [
                values[name]
                for values in run_metrics
                if name in values
            ]
            if not values:
                continue
            interval = bootstrap_interval(
                values,
                replicates=args.replicates,
                seed=args.seed,
            )
            metrics[name] = {
                "mean": interval.estimate,
                "ci_lower": interval.lower,
                "ci_upper": interval.upper,
                "confidence": interval.confidence,
                "replicates": interval.replicates,
                "bootstrap_seed": args.seed,
                "observations": len(values),
            }
        summaries.append({
            **_identity_fields(identity),
            "runs": len(runs),
            "metrics": metrics,
        })

    output = {
        "bootstrap_unit": "stream_or_dataset",
        "replicates": args.replicates,
        "bootstrap_seed": args.seed,
        "include_partial": bool(args.include_partial),
        "excluded_partial_runs": excluded_partial_runs,
        "sources": [str(path.resolve()) for path in experiment_files],
        "groups": summaries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True, allow_nan=False)

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for group in summaries:
            for metric, interval in group["metrics"].items():
                rows.append({
                    **{
                        key: (
                            _canonical_group_value(group[key])
                            if key in STRUCTURED_GROUP_FIELDS
                            else group[key]
                        )
                        for key in (*GROUP_FIELDS, "runs")
                    },
                    "metric": metric,
                    **interval,
                })
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    *GROUP_FIELDS,
                    "runs",
                    "metric",
                    "mean",
                    "ci_lower",
                    "ci_upper",
                    "confidence",
                    "replicates",
                    "bootstrap_seed",
                    "observations",
                ),
            )
            writer.writeheader()
            writer.writerows(rows)
    print(
        {
            "output": str(output_path),
            "groups": len(summaries),
            "files": len(experiment_files),
            "excluded_partial_runs": excluded_partial_runs,
        }
    )


if __name__ == "__main__":
    main()
