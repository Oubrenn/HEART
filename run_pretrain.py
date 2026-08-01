"""Pretrain a probabilistic backbone and context-only reference."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import load_experiment_config
from data import load_series
from data.dataset_loader import dataset_fingerprint
from experiment_utils import (
    checkpoint_config_snapshot,
    config_fingerprint,
    resolve_device,
    save_json,
    seed_everything,
)
from training import pretrain, save_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Illness")
    parser.add_argument("--model", default="pdlinear")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--data-file")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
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
    lookback = int(dataset_config["lookback"])
    horizon = int(args.horizon or dataset_config["horizons"][0])
    if horizon not in dataset_config["horizons"]:
        raise ValueError(f"horizon {horizon} is outside the registered dataset protocol")
    device = resolve_device(args.device)
    result = pretrain(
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
        seed=args.seed,
        max_batches=args.max_batches,
    )
    output = Path(args.output or f"checkpoints/{series.name}/{config['model_config']['name']}_L{lookback}_H{horizon}_s{args.seed}.pt")
    save_checkpoint(
        output,
        result,
        dataset_name=series.name,
        model_name=str(config["model_config"]["name"]),
        lookback=lookback,
        horizon=horizon,
        columns=series.columns,
        seed=args.seed,
        dataset_fingerprint=str(data_identity["digest"]),
        config_fingerprint=config_identity,
        training_config={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_batches": args.max_batches,
            "seed": args.seed,
        },
    )
    summary = {
        "checkpoint": str(output.resolve()),
        "dataset": series.name,
        "model": config["model_config"]["name"],
        "device": str(device),
        "lookback": lookback,
        "horizon": horizon,
        "metrics": result.metrics,
        "calibration": result.calibration,
        "fingerprints": {
            "dataset": data_identity,
            "config": config_identity,
        },
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_batches": args.max_batches,
            "seed": args.seed,
        },
        "protocol_config": protocol_config,
    }
    save_json(output.with_suffix(".json"), summary)
    print(
        {
            "checkpoint": str(output.resolve()),
            "dataset": series.name,
            "model": config["model_config"]["name"],
            "device": str(device),
            "dataset_fingerprint": data_identity["digest"],
            **result.metrics,
        }
    )


if __name__ == "__main__":
    main()
