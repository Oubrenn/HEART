from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from aggregate_results import (
    _identity,
    _is_complete,
    _run_metrics,
    _runs,
    main as aggregate_main,
)
from data import series_from_tensor
from evaluation import (
    bootstrap_interval,
    compute_action_metrics,
    compute_delay_metrics,
    compute_forecast_metrics,
    compute_selective_metrics,
)
from experiment_utils import (
    checkpoint_config_snapshot,
    config_fingerprint,
    training_metadata_complete,
)
from models import ForecastDistribution, MatchedReferenceForecaster
from run_intervention import _intervention_params
from training import load_checkpoint, pretrain, save_checkpoint


class EvaluationTests(unittest.TestCase):
    _DIGEST = "a" * 64

    def test_aggregate_run_filter_rejects_prior_summaries(self):
        self.assertEqual(_runs({"bootstrap_unit": "stream_or_dataset", "groups": []}), [])
        run = {"dataset": "toy", "metrics": {"nll": 1.0}}
        self.assertEqual(_runs(run), [run])
        self.assertIsNone(_identity(run, {}))
        identity = _identity(
            {**run, "model": "dlinear", "horizon": 24, "intervention": "burst"},
            {},
        )
        self.assertIsNotNone(identity)
        self.assertIn(24, identity)
        self.assertIn("burst", identity)

    def test_protocol_fingerprint_is_path_independent_and_training_is_fail_closed(self):
        config = {
            "model_config": {"name": "probabilistic_dlinear"},
            "online": {"update_steps": 1},
            "evidence": {"alpha": 0.05},
            "action": {"widen_factor": 2.0},
        }
        left = checkpoint_config_snapshot(
            config, {"name": "toy", "file": "left.csv", "lookback": 8}
        )
        right = checkpoint_config_snapshot(
            config,
            {
                "name": "toy",
                "file": "D:/moved/right.csv",
                "file_aliases": ["alias.csv"],
                "lookback": 8,
            },
        )
        self.assertEqual(config_fingerprint(left), config_fingerprint(right))
        self.assertFalse(training_metadata_complete({}))
        self.assertFalse(
            training_metadata_complete(
                {
                    "epochs": 1,
                    "batch_size": 8,
                    "learning_rate": 1e-3,
                    "max_batches": 1,
                }
            )
        )
        self.assertTrue(
            training_metadata_complete(
                {
                    "epochs": 1,
                    "batch_size": 8,
                    "learning_rate": 1e-3,
                    "max_batches": None,
                }
            )
        )

    def test_aggregate_identity_and_completeness_use_run_parameters(self):
        run = {
            "dataset": "toy",
            "model": "dlinear",
            "data_fingerprint": self._DIGEST,
            "config_fingerprint": self._DIGEST,
            "method": "periodic_update",
            "lookback": 8,
            "horizon": 2,
            "complete_run": True,
            "training_complete": True,
            "max_steps": None,
            "events_processed": 2,
            "expected_events": 2,
            "scored_coordinates": 3,
            "events": [{"time": 1}, {"time": 2}],
            "metrics": {"nll": 1.0, "scored_coordinates": 3},
            "method_params": {"period": 4, "learning_rate": 1e-4},
        }
        self.assertTrue(_is_complete(run, {}))
        altered = {**run, "method_params": {"period": 8, "learning_rate": 1e-4}}
        self.assertNotEqual(_identity(run, {}), _identity(altered, {}))
        training_altered = {
            **run,
            "experiment_config": {"training": {"epochs": 5, "max_batches": 1}},
        }
        self.assertNotEqual(_identity(run, {}), _identity(training_altered, {}))
        inconsistent = {**run, "events_processed": 1}
        self.assertFalse(_is_complete(inconsistent, {}))
        truncated_training = {**run, "training_complete": False}
        self.assertFalse(_is_complete(truncated_training, {}))
        capped_but_full = {**run, "max_steps": 999}
        self.assertFalse(_is_complete(capped_but_full, {}))
        different_outcome = {
            **run,
            "scored_coordinates": 2,
            "metrics": {"nll": 2.0, "scored_coordinates": 2},
        }
        self.assertEqual(_identity(run, {}), _identity(different_outcome, {}))

    def test_aggregate_excludes_partial_and_collects_top_level_metrics(self):
        complete = {
            "dataset": "toy",
            "model": "dlinear",
            "data_fingerprint": self._DIGEST,
            "config_fingerprint": self._DIGEST,
            "method": "periodic_update",
            "lookback": 8,
            "horizon": 2,
            "complete_run": True,
            "training_complete": True,
            "max_steps": None,
            "events_processed": 2,
            "expected_events": 2,
            "scored_coordinates": 3,
            "events": [{"time": 1}, {"time": 2}],
            "metrics": {"nll": 1.0, "scored_coordinates": 3},
            "actions": {"trust": 1, "revise": 1},
            "action_rates": {"trust": 0.5, "revise": 0.5},
            "action_accuracy": 0.75,
            "oracle_action_accuracy_non_monitor": 0.5,
            "revision_count": 1,
            "method_params": {"period": 4, "learning_rate": 1e-4},
            "experiment_config": {"online": {"update_steps": 1}},
        }
        partial = {
            **complete,
            "complete_run": False,
            "max_steps": 1,
            "events_processed": 1,
            "scored_coordinates": 1,
            "events": [{"time": 1}],
            "metrics": {"nll": 9.0, "scored_coordinates": 1},
        }
        scalar_metrics = _run_metrics(complete)
        self.assertEqual(scalar_metrics["revision_count"], 1.0)
        self.assertEqual(scalar_metrics["trust_rate"], 0.5)
        self.assertEqual(
            scalar_metrics["oracle_action_accuracy_non_monitor"], 0.5
        )
        nested_metrics = _run_metrics(
            {
                **complete,
                "delay_metrics": {"mean_delay": 3.0, "detection_rate": 0.5},
                "action_metrics": {
                    "macro_f1": 0.4,
                    "per_action": {"trust": {"f1": 0.8}},
                },
            }
        )
        self.assertEqual(nested_metrics["delay_metrics.mean_delay"], 3.0)
        self.assertEqual(nested_metrics["action_metrics.per_action.trust.f1"], 0.8)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "runs.json"
            output = root / "aggregate.json"
            partial_output = root / "aggregate_partial.json"
            source.write_text(json.dumps({"runs": [complete, partial]}), encoding="utf-8")
            with patch(
                "sys.argv",
                [
                    "aggregate_results.py",
                    str(source),
                    "--output",
                    str(output),
                    "--replicates",
                    "20",
                    "--seed",
                    "17",
                ],
            ), patch("builtins.print"):
                aggregate_main()
            aggregated = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(aggregated["bootstrap_seed"], 17)
            self.assertEqual(aggregated["excluded_partial_runs"], 1)
            self.assertEqual(len(aggregated["groups"]), 1)
            group = aggregated["groups"][0]
            self.assertTrue(group["complete_run"])
            self.assertEqual(group["runs"], 1)
            self.assertEqual(group["method_params"]["period"], 4)
            self.assertAlmostEqual(group["metrics"]["nll"]["mean"], 1.0)
            self.assertAlmostEqual(
                group["metrics"]["oracle_action_accuracy_non_monitor"]["mean"],
                0.5,
            )
            self.assertEqual(
                group["metrics"]["nll"]["bootstrap_seed"], 17
            )
            self.assertEqual(group["metrics"]["nll"]["observations"], 1)

            with patch(
                "sys.argv",
                [
                    "aggregate_results.py",
                    str(source),
                    "--output",
                    str(partial_output),
                    "--replicates",
                    "20",
                    "--include-partial",
                ],
            ), patch("builtins.print"):
                aggregate_main()
            with_partial = json.loads(partial_output.read_text(encoding="utf-8"))
            self.assertEqual(len(with_partial["groups"]), 2)
            self.assertEqual(
                {group["complete_run"] for group in with_partial["groups"]},
                {True, False},
            )

    def test_intervention_strength_metadata_matches_effective_parameters(self):
        self.assertEqual(
            _intervention_params("regime_shift", 0.25),
            {"strength": 0.25},
        )
        self.assertEqual(
            _intervention_params("innovation_burst", 0.25),
            {"innovation_scale": 4.0},
        )
        self.assertNotIn(
            "strength", _intervention_params("history_destruction", 0.25)
        )
        self.assertNotIn("strength", _intervention_params("missing_block", 0.25))

    def test_forecast_action_delay_selective_and_bootstrap_metrics(self):
        prediction = ForecastDistribution(
            mean=torch.zeros(2, 3, 1),
            scale=torch.ones(2, 3, 1),
        )
        forecast = compute_forecast_metrics(prediction, torch.zeros(2, 3, 1))
        self.assertAlmostEqual(forecast.mse, 0.0)
        self.assertGreater(forecast.coverage, 0.99)
        actions = compute_action_metrics(
            ["trust", "revise", "abstain"],
            ["trust", "revise", "monitor"],
        )
        self.assertAlmostEqual(actions.accuracy, 2 / 3)
        delay = compute_delay_metrics([10, 30], [12, 35, 50], tolerance=10)
        self.assertEqual(delay.detected, 2)
        self.assertEqual(delay.false_alarms, 1)
        selective = compute_selective_metrics(
            torch.tensor([1.0, 0.5, 2.0]),
            torch.tensor([0.8, 0.9, 0.1]),
        )
        self.assertGreaterEqual(selective.aurc, 0.0)
        interval = bootstrap_interval([1.0, 2.0, 3.0], replicates=50)
        self.assertLessEqual(interval.lower, interval.estimate)
        self.assertGreaterEqual(interval.upper, interval.estimate)


class CheckpointTests(unittest.TestCase):
    def test_matched_reference_round_trip(self):
        values = torch.sin(torch.arange(240).float()[:, None] / 8.0)
        series = series_from_tensor(values)
        result = pretrain(
            series,
            model_config={"name": "probabilistic_dlinear", "moving_avg": 5},
            lookback=16,
            horizon=4,
            device="cpu",
            epochs=1,
            batch_size=8,
            max_batches=1,
        )
        self.assertIsInstance(result.reference, MatchedReferenceForecaster)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(
                path,
                result,
                dataset_name=series.name,
                model_name="probabilistic_dlinear",
                lookback=16,
                horizon=4,
                columns=series.columns,
            )
            challenger, reference, payload = load_checkpoint(path, device="cpu")
            self.assertEqual(payload["reference_type"], "matched_backbone")
            self.assertIs(type(payload["provenance"]["torch"]), str)
            self.assertIsInstance(reference, MatchedReferenceForecaster)
            context = torch.randn(1, 4, series.context_dim)
            history = torch.randn(1, 16, series.channels)
            self.assertEqual(challenger(history, context).shape, torch.Size((1, 4, 1)))

    def test_checkpoint_fingerprints_are_enforced(self):
        values = torch.sin(torch.arange(160).float()[:, None] / 8.0)
        series = series_from_tensor(values)
        result = pretrain(
            series,
            model_config={"name": "probabilistic_dlinear", "moving_avg": 5},
            lookback=12,
            horizon=3,
            device="cpu",
            epochs=1,
            batch_size=8,
            max_batches=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(
                path,
                result,
                dataset_name=series.name,
                model_name="probabilistic_dlinear",
                lookback=12,
                horizon=3,
                columns=series.columns,
                dataset_fingerprint="a" * 64,
                config_fingerprint="b" * 64,
            )
            load_checkpoint(
                path,
                device="cpu",
                expected_dataset_fingerprint="a" * 64,
                expected_config_fingerprint="b" * 64,
            )
            with self.assertRaisesRegex(ValueError, "dataset fingerprint"):
                load_checkpoint(
                    path,
                    device="cpu",
                    expected_dataset_fingerprint="c" * 64,
                )

    def test_checkpoint_resource_limit_is_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "too-large.pt"
            path.write_bytes(b"0" * 64)
            with patch("training.torch.load") as mocked_load:
                with self.assertRaisesRegex(ValueError, "file exceeds"):
                    load_checkpoint(path, device="cpu", max_file_bytes=32)
                mocked_load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
