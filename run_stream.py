"""Run the causal HEART online test protocol from a pretrained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import load_experiment_config
from data import dataset_fingerprint, load_series
from baselines import build_baseline
from experiment import run_baseline_stream, run_heart_stream
from experiment_utils import (
    checkpoint_config_snapshot,
    config_fingerprint,
    resolve_device,
    save_json,
    seed_everything,
    training_metadata_complete,
)
from training import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--method",
        choices=(
            "heart",
            "frozen",
            "continuous_update",
            "periodic_update",
            "loss_threshold",
            "adwin_update",
            "uncertainty_only",
            "two_forecast",
            "tafas",
        ),
        default="heart",
    )
    parser.add_argument("--dataset", default="Illness")
    parser.add_argument("--model", default="pdlinear")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--data-file")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--loss-threshold", type=float)
    parser.add_argument("--uncertainty-threshold", type=float, default=1.0)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    config = load_experiment_config(args.dataset, args.model)
    dataset_config = dict(config["dataset"])
    if args.data_file:
        dataset_config["file"] = args.data_file
        dataset_config.pop("file_aliases", None)
    series = load_series(dataset_config, args.data_root)
    data_identity = dataset_fingerprint(series)
    protocol_config = checkpoint_config_snapshot(config, dataset_config)
    config_identity = config_fingerprint(protocol_config)
    device = resolve_device(args.device)
    challenger, reference, payload = load_checkpoint(
        args.checkpoint,
        model_name=str(config["model_config"]["name"]),
        device=device,
        expected_dataset_fingerprint=str(data_identity["digest"]),
        expected_config_fingerprint=config_identity,
    )
    if tuple(payload["columns"]) != series.columns:
        raise ValueError("checkpoint target columns do not match the loaded dataset")
    if payload["dataset"] != series.name:
        raise ValueError("checkpoint dataset does not match --dataset")
    expected_context = int(payload["model_kwargs"].get("context_features", 0))
    if expected_context != series.context_dim:
        raise ValueError(
            "checkpoint context width does not match the current causal data protocol: "
            f"checkpoint={expected_context}, data={series.context_dim}; rerun run_pretrain.py"
        )
    lookback, horizon = int(payload["lookback"]), int(payload["horizon"])
    if lookback != int(dataset_config["lookback"]):
        raise ValueError("checkpoint lookback does not match the dataset protocol")
    if horizon not in tuple(int(value) for value in dataset_config["horizons"]):
        raise ValueError("checkpoint horizon is outside the registered dataset protocol")
    training_config = payload.get("training_config")
    if not isinstance(training_config, dict):
        training_config = {"source": "legacy_checkpoint", "metadata_available": False}
    training_identity = {
        key: value for key, value in training_config.items() if key != "seed"
    }
    training_complete = training_metadata_complete(training_config)
    learning_rate = float(config["online"]["learning_rate"])
    update_steps = int(config["online"]["update_steps"])
    widen_factor = float(config["action"]["widen_factor"])
    if args.method == "heart":
        result = run_heart_stream(
            challenger=challenger,
            reference=reference,
            series=series,
            lookback=lookback,
            horizon=horizon,
            calibration=payload["calibration"],
            device=device,
            learning_rate=learning_rate,
            update_steps=update_steps,
            buffer_size=int(config["online"]["reference_window"]),
            alpha=float(config["evidence"]["alpha"]),
            min_samples=int(config["evidence"]["min_samples"]),
            require_window_agreement=bool(config["evidence"]["require_window_agreement"]),
            widen_factor=widen_factor,
            max_steps=args.max_steps,
        )
        method_params = dict(result["method_params"])
    else:
        common = {
            "learning_rate": learning_rate,
            "update_steps": update_steps,
        }
        threshold_source: str | None = None
        if args.method == "periodic_update":
            common["period"] = args.period
        elif args.method == "loss_threshold":
            threshold_source = (
                "checkpoint.metrics.val_nll_q"
                if args.loss_threshold is None
                else "cli"
            )
            common["threshold"] = float(
                payload["metrics"]["val_nll_q"]
                if args.loss_threshold is None
                else args.loss_threshold
            )
        elif args.method == "uncertainty_only":
            common["uncertainty_threshold"] = args.uncertainty_threshold
        elif args.method == "two_forecast":
            common = {
                "learning_rate": learning_rate,
                "threshold": float(payload["calibration"].get("utility_margin_v", 0.0)),
            }
            threshold_source = "checkpoint.calibration.utility_margin_v"
        baseline = build_baseline(args.method, challenger, **common)
        result = run_baseline_stream(
            baseline=baseline,
            series=series,
            lookback=lookback,
            horizon=horizon,
            device=device,
            widen_factor=widen_factor,
            max_steps=args.max_steps,
        )
        method_params = {**common, "widen_factor": widen_factor}
        if threshold_source is not None:
            method_params["threshold_source"] = threshold_source
        if args.method == "adwin_update":
            method_params["delta"] = 0.002
        elif args.method == "tafas":
            method_params["period_multiplier"] = 1
    result.update(
        {
            "dataset": series.name,
            "model": payload["model"],
            "device": str(device),
            "seed": args.seed,
            "method": args.method,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "provenance": payload.get("provenance", {}),
            "fingerprints": {
                "dataset": data_identity,
                "config": config_identity,
                "checkpoint": payload.get("fingerprints", {}),
            },
            "data_fingerprint": str(data_identity["digest"]),
            "config_fingerprint": config_identity,
            "training_config": training_config,
            "training_complete": bool(training_complete),
            "method_params": method_params,
            "experiment_config": {
                **protocol_config,
            }
            | {
                "training": training_identity,
                "checkpoint_config_fingerprint": payload.get(
                    "fingerprints", {}
                ).get("config"),
            },
        }
    )
    limit_suffix = "" if args.max_steps is None else f"_max{args.max_steps}"
    output = Path(
        args.output
        or (
            f"results/{series.name}_{payload['model']}_{args.method}"
            f"_H{payload['horizon']}_s{args.seed}{limit_suffix}.json"
        )
    )
    save_json(output, result)
    print({"output": str(output.resolve()), **result["metrics"], "actions": result["actions"]})


if __name__ == "__main__":
    main()
