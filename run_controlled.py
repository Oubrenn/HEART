"""Run HEART on controlled Switch-AR or Switch-VAR streams."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from baselines import build_baseline
from config import read_yaml
from data import dataset_fingerprint, series_from_tensor
from evaluation import compute_action_metrics, compute_delay_metrics
from experiment import run_baseline_stream, run_heart_stream
from experiment_utils import config_fingerprint, resolve_device, save_json, seed_everything
from synthetic import Regime, SwitchAR, SwitchVAR
from training import pretrain


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", choices=("ar", "var"), default="ar")
    parser.add_argument(
        "--regime",
        choices=tuple(item.value for item in Regime) + ("all",),
        default="all",
    )
    parser.add_argument("--model", default="pdlinear")
    parser.add_argument(
        "--method",
        choices=("heart", "uncertainty_only"),
        default="heart",
    )
    parser.add_argument("--uncertainty-threshold", type=float, default=1.0)
    parser.add_argument("--length", type=int, default=1200)
    parser.add_argument("--streams", type=int, default=1)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--context-dim", type=int, default=2)
    parser.add_argument("--lookback", type=int, default=48)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 1.0],
        help="normalized mechanism strengths for non-trust regimes",
    )
    parser.add_argument("--burst-duration", type=int)
    parser.add_argument("--burst-multiplier", type=float, default=4.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="results/controlled.json")
    return parser.parse_args()


def _oracle_action(phase: int) -> str:
    if phase == 1:
        return "revise"
    if phase in {2, 3}:
        return "abstain"
    return "trust"


def main() -> None:
    args = parse_args()
    if args.length <= args.lookback + args.horizon:
        raise ValueError("length is too short for lookback and horizon")
    if args.streams <= 0:
        raise ValueError("streams must be positive")
    if args.channels <= 0 or args.context_dim < 0:
        raise ValueError("channels must be positive and context_dim non-negative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0.0:
        raise ValueError("learning-rate must be finite and positive")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model_config = read_yaml(Path("configs/models") / f"{args.model}.yaml")
    heart_config = read_yaml(Path("configs/heart.yaml"))
    regimes = list(Regime) if args.regime == "all" else [Regime(args.regime)]
    strengths = tuple(sorted(set(float(value) for value in args.strengths)))
    if not strengths or any(not 0.0 < value <= 1.0 for value in strengths):
        raise ValueError("--strengths must contain values in (0, 1]")
    if args.burst_duration is not None and args.burst_duration <= 0:
        raise ValueError("--burst-duration must be positive")
    if not math.isfinite(args.burst_multiplier) or args.burst_multiplier < 1.0:
        raise ValueError("--burst-multiplier must be at least one")
    shift_time = int(args.length * 0.72)
    recovery_time = int(args.length * 0.86)
    burst_duration = int(args.burst_duration or max(1, args.length // 10))
    protocol_config = {
        "model_config": model_config,
        "online": heart_config["online"],
        "evidence": heart_config["evidence"],
        "action": heart_config["action"],
        "training": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "max_batches": args.max_batches,
        },
        "controlled": {
            "method": args.method,
            "uncertainty_threshold": (
                args.uncertainty_threshold
                if args.method == "uncertainty_only"
                else None
            ),
            "generator": args.generator,
            "length": int(args.length),
            "streams_per_condition": int(args.streams),
            "channels": 1 if args.generator == "ar" else int(args.channels),
            "context_dim": 0 if args.generator == "ar" else int(args.context_dim),
            "lookback": int(args.lookback),
            "horizon": int(args.horizon),
            "shift_time": shift_time,
            "recovery_time": recovery_time,
            "burst_duration": burst_duration,
            "burst_multiplier": float(args.burst_multiplier),
            "strengths": list(strengths),
        },
    }
    protocol_fingerprint = config_fingerprint(protocol_config)
    runs: list[dict] = []

    for regime in regimes:
        regime_strengths = (0.0,) if regime is Regime.TRUST else strengths
        for strength in regime_strengths:
            for stream_index in range(args.streams):
                run_seed = args.seed + stream_index
                seed_everything(run_seed)
                generation = {
                    "regime": regime,
                    "n_streams": 1,
                    "seed": run_seed,
                    "shift_time": shift_time,
                    "recovery_time": (
                        recovery_time if regime is Regime.RECURRING else None
                    ),
                    "burst_duration": burst_duration,
                    "burst_multiplier": args.burst_multiplier,
                    "strength": strength,
                }
                if args.generator == "ar":
                    generated = SwitchAR(args.length).generate(**generation)
                else:
                    generated = SwitchVAR(
                        args.channels,
                        args.context_dim,
                        args.length,
                    ).generate(**generation)
                series = series_from_tensor(
                    generated.target[0],
                    name=f"switch_{args.generator}_{regime.value}",
                    context=None if generated.context is None else generated.context[0],
                )
                data_identity = dataset_fingerprint(series)
                pretrained = pretrain(
                    series,
                    model_config=model_config,
                    lookback=args.lookback,
                    horizon=args.horizon,
                    device=device,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    calibration_learning_rate=float(
                        heart_config["online"]["learning_rate"]
                    ),
                    calibration_update_steps=int(
                        heart_config["online"]["update_steps"]
                    ),
                    calibration_buffer_size=int(
                        heart_config["online"]["reference_window"]
                    ),
                    clipping_quantile=float(
                        heart_config["evidence"]["clipping_quantile"]
                    ),
                    seed=run_seed,
                    max_batches=args.max_batches,
                )
                if args.method == "heart":
                    result = run_heart_stream(
                        challenger=pretrained.challenger,
                        reference=pretrained.reference,
                        series=series,
                        lookback=args.lookback,
                        horizon=args.horizon,
                        calibration=pretrained.calibration,
                        device=device,
                        learning_rate=float(heart_config["online"]["learning_rate"]),
                        update_steps=int(heart_config["online"]["update_steps"]),
                        buffer_size=int(heart_config["online"]["reference_window"]),
                        alpha=float(heart_config["evidence"]["alpha"]),
                        min_samples=int(heart_config["evidence"]["min_samples"]),
                        require_window_agreement=bool(
                            heart_config["evidence"]["require_window_agreement"]
                        ),
                        widen_factor=float(heart_config["action"]["widen_factor"]),
                        max_steps=args.max_steps,
                    )
                else:
                    baseline = build_baseline(
                        "uncertainty_only",
                        pretrained.challenger,
                        learning_rate=float(heart_config["online"]["learning_rate"]),
                        uncertainty_threshold=args.uncertainty_threshold,
                        widen_factor=float(heart_config["action"]["widen_factor"]),
                    )
                    result = run_baseline_stream(
                        baseline=baseline,
                        series=series,
                        lookback=args.lookback,
                        horizon=args.horizon,
                        device=device,
                        widen_factor=float(heart_config["action"]["widen_factor"]),
                        max_steps=args.max_steps,
                    )
                expected_actions: list[str] = []
                predicted_actions: list[str] = []
                for event in result["events"]:
                    oracle = _oracle_action(
                        int(generated.regime[event["time"]].item())
                    )
                    predicted = event["action"]
                    event["oracle_action"] = oracle
                    expected_actions.append(oracle)
                    predicted_actions.append(predicted)
                metrics = compute_action_metrics(expected_actions, predicted_actions)
                compared = sum(action != "monitor" for action in predicted_actions)
                correct_non_monitor = sum(
                    predicted == expected
                    for expected, predicted in zip(expected_actions, predicted_actions)
                    if predicted != "monitor"
                )
                change_times = [
                    int(result["events"][index]["time"])
                    for index in range(1, len(expected_actions))
                    if expected_actions[index] != expected_actions[index - 1]
                ]
                alarm_times = [
                    int(result["events"][index]["time"])
                    for index in range(1, len(predicted_actions))
                    if predicted_actions[index] != predicted_actions[index - 1]
                    and predicted_actions[index] == expected_actions[index]
                ]
                delay = compute_delay_metrics(
                    change_times,
                    alarm_times,
                    tolerance=2 * args.lookback,
                )
                if regime is Regime.TRANSIENT:
                    duration = min(burst_duration, args.length - shift_time)
                elif regime is Regime.RECURRING:
                    duration = recovery_time - shift_time
                elif regime is Regime.TRUST:
                    duration = 0
                else:
                    duration = args.length - shift_time
                result.update(
                    {
                        "dataset": series.name,
                        "model": model_config["name"],
                        "method": args.method,
                        "generator": args.generator,
                        "regime": regime.value,
                        "strength": None if regime is Regime.TRUST else strength,
                        "duration": duration,
                        "stream": stream_index,
                        "seed": run_seed,
                        "training_complete": args.max_batches is None,
                        "oracle_action_accuracy": metrics.accuracy,
                        "decision_coverage": compared / max(1, len(predicted_actions)),
                        "oracle_action_accuracy_non_monitor": (
                            None if compared == 0 else correct_non_monitor / compared
                        ),
                        "action_metrics": metrics.as_dict(),
                        "delay_metrics": delay.as_dict(),
                        "validation": pretrained.metrics,
                        "fingerprints": {
                            "dataset": data_identity,
                            "config": protocol_fingerprint,
                        },
                        "experiment_config": protocol_config,
                    }
                )
                runs.append(result)

    summary = {
        "experiment": "controlled",
        "device": str(device),
        "experiment_config": protocol_config,
        "config_fingerprint": protocol_fingerprint,
        "runs": runs,
    }
    save_json(args.output, summary)
    print(
        {
            "output": str(Path(args.output).resolve()),
            "runs": len(runs),
            "mean_nll": sum(
                run["metrics"].get("heart_nll", run["metrics"].get("nll"))
                for run in runs
            ) / len(runs),
        }
    )


if __name__ == "__main__":
    main()
