from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import build_baseline
from data import CausalWindowDataset, load_series, series_from_tensor
from heart.history_ablation import ContextOnlyReferenceBuilder
from models import (
    MatchedReferenceForecaster,
    ProbabilisticDLinear,
    ProbabilisticITransformer,
    ProbabilisticPatchTST,
)


class DataProtocolTests(unittest.TestCase):
    def test_scaler_fits_train_only_and_targets_stay_in_split(self):
        with tempfile.TemporaryDirectory() as directory:
            length = 100
            frame = pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=length, freq="h"),
                    "value": np.r_[np.arange(60), np.arange(40) + 1000],
                }
            )
            path = Path(directory) / "series.csv"
            frame.to_csv(path, index=False)
            series = load_series(
                {
                    "name": "toy",
                    "file": str(path),
                    "split": {"train": 0.6, "val": 0.2, "test": 0.2},
                }
            )
            self.assertLess(float(series.values[:60].mean().abs()), 1e-6)
            self.assertGreater(float(series.values[80:].mean()), 10.0)
            windows = CausalWindowDataset(series, "test", lookback=8, horizon=4)
            self.assertTrue(windows)
            self.assertGreaterEqual(windows[0].origin, 80)
            self.assertLessEqual(windows[-1].origin + 4, 100)
            self.assertEqual(windows[0].future_context.shape[-1], series.context_dim)

    def test_tensor_series_adds_past_missing_pattern_only(self):
        values = torch.arange(240, dtype=torch.float32).view(120, 2)
        values[70:75, 0] = float("nan")
        series = series_from_tensor(values)
        windows = CausalWindowDataset(series, "test", lookback=12, horizon=4)
        window = windows[0]
        expected = series.missing_mask[window.origin - 12 : window.origin].float().mean(0)
        torch.testing.assert_close(window.future_context[0, -2:], expected)


class ModelProtocolTests(unittest.TestCase):
    def test_three_tslib_backbones_and_matched_reference(self):
        history = torch.randn(2, 24, 3)
        context = torch.randn(2, 8, 5)
        constructors = (
            lambda: ProbabilisticDLinear(24, 8, 3, 5),
            lambda: ProbabilisticITransformer(
                24, 8, 3, 5, d_model=16, n_heads=4, e_layers=1, d_ff=32
            ),
            lambda: ProbabilisticPatchTST(
                24,
                8,
                3,
                5,
                d_model=16,
                n_heads=4,
                e_layers=1,
                d_ff=32,
                patch_len=8,
                stride=4,
            ),
        )
        builder = ContextOnlyReferenceBuilder()
        revealed = torch.randn(20, 3)
        reference_context = builder.build(
            context=context, revealed_buffer=revealed, current_history=None
        )
        for construct in constructors:
            model = construct()
            prediction = model(history, context)
            self.assertEqual(prediction.shape, torch.Size((2, 8, 3)))
            self.assertTrue(bool((prediction.scale > 0).all()))
            reference = MatchedReferenceForecaster(
                model,
                reference_context_features=reference_context.shape[-1],
                hidden_size=16,
            )
            reference_prediction = reference(None, reference_context)
            self.assertEqual(reference_prediction.shape, prediction.shape)
            reference_prediction.mean.mean().backward()
            self.assertTrue(
                all(
                    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                    for parameter in reference.parameters()
                )
            )
            with self.assertRaises(ValueError):
                reference(history, reference_context)


class BaselineProtocolTests(unittest.TestCase):
    def test_all_baseline_factories_issue_then_reveal(self):
        model = ProbabilisticDLinear(12, 4, 2, 3)
        names = (
            ("frozen", {}),
            ("continuous_update", {}),
            ("periodic_update", {"period": 2}),
            ("loss_threshold", {"threshold": 0.0}),
            ("adwin_update", {}),
            ("uncertainty_only", {"uncertainty_threshold": 1.0}),
            ("two_forecast", {}),
            ("tafas", {}),
        )
        history = torch.randn(12, 2)
        context = torch.randn(4, 3)
        for name, kwargs in names:
            baseline = build_baseline(name, model, **kwargs)
            baseline.issue(
                origin=20,
                history=history,
                context=context,
                target_times=[20, 21, 22, 23],
            )
            result = baseline.step(current_time=20, target=torch.randn(2))
            self.assertEqual(len(result.revealed), 1)


if __name__ == "__main__":
    unittest.main()
