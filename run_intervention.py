"""Run semi-synthetic causal interventions on real forecasting datasets."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path

import torch

from config import load_experiment_config
from data import dataset_fingerprint, load_series
from experiment import run_heart_stream
from experiment_utils import (
    checkpoint_config_snapshot,
    config_fingerprint,
    resolve_device,
    save_json,
    seed_everything,
    training_metadata_complete,
)
from interventions import (
    history_destruction,
    innovation_burst,
    missing_block,
    recurring_regime,
    regime_shift,
)
from training import load_checkpoint, pretrain


INTERVENTIONS = (
    "regime_shift",
    "innovation_burst",
    "history_destruction",
    "missing_block",
    "recurring_regime",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Illness")
    parser.add_argument("--model", default="pdlinear")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--data-file")
    parser.add_argument("--checkpoint")
    parser.add_argument("--intervention", choices=INTERVENTIONS + ("all",), default="all")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--duration", type=int)
    parser.add_argument("--start-offset", type=int, default=12)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="results/interventions.json")
    return parser.parse_args()


def _inject(
    name: str,
    values: torch.Tensor,
    missing: torch.Tensor,
    *,
    start: int,
    duration: int,
    strength: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int | None]:
    underlying_truth: torch.Tensor | None = None
    recovery: int | None = None
    if name == "regime_shift":
        changed = regime_shift(values, start, duration=duration, strength=strength)
    elif name == "innovation_burst":
        changed = innovation_burst(values, start, duration=duration, scale=4.0, seed=seed)
    elif name == "history_destruction":
        changed = history_destruction(values, start, duration=duration, seed=seed)
    elif name == "missing_block":
        underlying_truth = values.clone()
        changed, injected_mask = missing_block(
            values,
            start,
            duration=duration,
            fill_value=0.0,
            return_mask=True,
        )
        missing = missing | injected_mask
    elif name == "recurring_regime":
        recovery = start + duration
        changed = recurring_regime(
            values,
            start,
            recovery_time=recovery,
            strength=strength,
        )
    else:
        raise ValueError(name)
    return changed, missing, underlying_truth, recovery


def _oracle(name: str, timestamp: int, start: int, stop: int, recovery: int | None) -> str:
    if timestamp < start or timestamp >= stop:
        return "trust"
    if name in {"regime_shift", "recurring_regime"}:
        return "revise"
    if name in {"innovation_burst", "history_destruction"}:
        return "abstain"
    return "monitor"


def _intervention_params(name: str, strength: float) -> dict[str, object]:
    if name in {"regime_shift", "recurring_regime"}:
        return {"strength": float(strength)}
    if name == "innovation_burst":
        return {"innovation_scale": 4.0}
    if name == "history_destruction":
        return {
            "resampling": "revealed_prefix_bootstrap",
            "independent_channels": True,
        }
    if name == "missing_block":
        return {"fill_value": 0.0, "all_channels": True}
    raise ValueError(name)


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")
    if not math.isfinite(args.strength) or not 0.0 < args.strength <= 1.0:
        raise ValueError("--strength must lie in (0, 1]")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise ValueError("--learning-rate must be finite and positive")
    if args.duration is not None and args.duration <= 0:
        raise ValueError("--duration must be positive")
    if args.start_offset < 0:
        raise ValueError("--start-offset cannot be negative")
    seed_everything(args.seeds[0])
    config = load_experiment_config(args.dataset, args.model)
    dataset_config = dict(config["dataset"])
    if args.data_file:
        dataset_config["file"] = args.data_file
        dataset_config.pop("file_aliases", None)
    series = load_series(dataset_config, args.data_root)
    data_identity = dataset_fingerprint(series)
    protocol_config = checkpoint_config_snapshot(config, dataset_config)
    config_identity = config_fingerprint(protocol_config)
    lookback = int(dataset_config["lookback"])
    horizon = int(args.horizon or dataset_config["horizons"][0])
    if horizon not in tuple(int(value) for value in dataset_config["horizons"]):
        raise ValueError("horizon is outside the registered dataset protocol")
    device = resolve_device(args.device)

    if args.checkpoint:
        base_q, base_r, payload = load_checkpoint(
            args.checkpoint,
            model_name=str(config["model_config"]["name"]),
            device=device,
            expected_dataset_fingerprint=str(data_identity["digest"]),
            expected_config_fingerprint=config_identity,
        )
        if payload["dataset"] != series.name:
            raise ValueError("checkpoint dataset does not match --dataset")
        if tuple(payload["columns"]) != series.columns:
            raise ValueError("checkpoint target columns do not match the loaded dataset")
        if int(payload["lookback"]) != lookback or int(payload["horizon"]) != horizon:
            raise ValueError("checkpoint window does not match requested intervention protocol")
        if int(payload["model_kwargs"].get("context_features", 0)) != series.context_dim:
            raise ValueError("checkpoint predates the current causal context protocol; pretrain again")
        calibration = payload["calibration"]
        validation = payload.get("metrics", {})
        checkpoint_training = payload.get("training_config")
        if not isinstance(checkpoint_training, dict):
            checkpoint_training = {
                "source": "legacy_checkpoint",
                "metadata_available": False,
            }
    else:
        fitted = pretrain(
            series,
            model_config=config["model_config"],
            lookback=lookback,
            horizon=horizon,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            calibration_learning_rate=float(config["online"]["learning_rate"]),
            calibration_update_steps=int(config["online"]["update_steps"]),
            calibration_buffer_size=int(config["online"]["reference_window"]),
            clipping_quantile=float(config["evidence"]["clipping_quantile"]),
            seed=args.seeds[0],
            max_batches=args.max_batches,
        )
        base_q, base_r = fitted.challenger, fitted.reference
        calibration, validation = fitted.calibration, fitted.metrics

    training_config = {
        **(
            checkpoint_training
            if args.checkpoint
            else {
                "epochs": int(args.epochs),
                "batch_size": int(args.batch_size),
                "max_batches": args.max_batches,
                "learning_rate": float(args.learning_rate),
                "seed": int(args.seeds[0]),
            }
        ),
        "source": "checkpoint" if args.checkpoint else "inline_pretrain",
    }
    training_identity = {
        key: value for key, value in training_config.items() if key != "seed"
    }

    names = INTERVENTIONS if args.intervention == "all" else (args.intervention,)
    test_start, test_end = series.boundaries.target_bounds("test")
    start = test_start + args.start_offset
    default_transient_duration = max(horizon, (test_end - start) // 3)
    runs: list[dict] = []

    for name in names:
        if args.duration is not None:
            duration = int(args.duration)
        elif name == "regime_shift":
            duration = test_end - start
        else:
            duration = default_transient_duration
        maximum = test_end - start - (1 if name == "recurring_regime" else 0)
        duration = min(duration, maximum)
        if duration <= 0:
            raise ValueError("intervention interval is empty")
        for seed in args.seeds:
            seed_everything(seed)
            intervention_params = _intervention_params(name, args.strength)
            changed, mask, underlying_truth, recovery = _inject(
                name,
                series.values,
                series.missing_mask,
                start=start,
                duration=duration,
                strength=args.strength,
                seed=seed,
            )
            perturbed = replace(series, values=changed, missing_mask=mask)
            result = run_heart_stream(
                challenger=deepcopy(base_q),
                reference=deepcopy(base_r),
                series=perturbed,
                lookback=lookback,
                horizon=horizon,
                calibration=calibration,
                device=device,
                learning_rate=float(config["online"]["learning_rate"]),
                update_steps=int(config["online"]["update_steps"]),
                buffer_size=int(config["online"]["reference_window"]),
                alpha=float(config["evidence"]["alpha"]),
                min_samples=int(config["evidence"]["min_samples"]),
                require_window_agreement=bool(
                    config["evidence"]["require_window_agreement"]
                ),
                widen_factor=float(config["action"]["widen_factor"]),
                max_steps=args.max_steps,
                truth_values=underlying_truth,
            )
            stop = recovery if recovery is not None else start + duration
            correct = 0
            for event in result["events"]:
                oracle = _oracle(name, event["time"], start, stop, recovery)
                event["oracle_action"] = oracle
                correct += int(event["action"] == oracle)
            result.update(
                {
                    "intervention": name,
                    "dataset": series.name,
                    "model": config["model_config"]["name"],
                    "method": "heart",
                    "seed": seed,
                    "start": start,
                    "stop": stop,
                    "start_offset": int(args.start_offset),
                    "duration": int(duration),
                    "strength": intervention_params.get("strength"),
                    "intervention_params": intervention_params,
                    "training_complete": training_metadata_complete(training_config),
                    "action_accuracy": correct / max(1, len(result["events"])),
                    "oracle_action_accuracy": correct / max(1, len(result["events"])),
                }
            )
            runs.append(result)

    output = {
        "experiment": "real_data_interventions",
        "dataset": series.name,
        "model": config["model_config"]["name"],
        "device": str(device),
        "validation": validation,
        "training_config": training_config,
        "fingerprints": {
            "dataset": data_identity,
            "config": config_identity,
        },
        "data_fingerprint": str(data_identity["digest"]),
        "config_fingerprint": config_identity,
        "experiment_config": {
            **protocol_config,
            "training": training_identity,
        },
        "runs": runs,
    }
    save_json(args.output, output)
    print(
        {
            "output": str(Path(args.output).resolve()),
            "runs": len(runs),
            "mean_action_accuracy": sum(run["action_accuracy"] for run in runs) / len(runs),
        }
    )


if __name__ == "__main__":
    main()
