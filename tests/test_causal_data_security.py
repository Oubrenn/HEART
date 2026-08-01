from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.causal_statistics import CausalPrefixMoments
from data.dataset_loader import dataset_fingerprint, load_series


class CausalReferenceStatisticsTests(unittest.TestCase):
    def test_shuffled_origins_receive_only_their_own_past_statistics(self) -> None:
        values = torch.tensor([[0.0], [2.0], [100.0], [200.0], [400.0]])
        moments = CausalPrefixMoments(values)
        context = torch.zeros(3, 2, 1)

        built = moments.build_context(context, torch.tensor([4, 2, 3]))

        torch.testing.assert_close(
            built[:, 0, 1], torch.tensor([75.5, 1.0, 34.0])
        )
        torch.testing.assert_close(
            built[:, 0, 2], torch.tensor([6800.75, 1.0, 2178.6667]), rtol=1e-5, atol=1e-5
        )

    def test_future_changes_do_not_change_an_earlier_origin(self) -> None:
        original = torch.arange(8, dtype=torch.float32).view(-1, 1)
        changed = original.clone()
        changed[4:] = 1_000_000.0
        origin = torch.tensor([4])

        left = CausalPrefixMoments(original).before(
            origin, device="cpu", dtype=torch.float32
        )
        right = CausalPrefixMoments(changed).before(
            origin, device="cpu", dtype=torch.float32
        )

        torch.testing.assert_close(left.mean, right.mean)
        torch.testing.assert_close(left.variance, right.variance)


class DatasetIntegrityTests(unittest.TestCase):
    @staticmethod
    def _config(path: Path, name: str = "Weather") -> dict[str, object]:
        return {
            "name": name,
            "file": str(path),
            "date_column": "date",
            "columns": "all",
            "split": {"train": 0.6, "val": 0.2, "test": 0.2},
        }

    def test_weather_drops_only_identical_duplicate_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            timestamps = list(pd.date_range("2024-01-01", periods=10, freq="h"))
            timestamps.insert(4, timestamps[3])
            values = list(range(10))
            values.insert(4, values[3])
            frame = pd.DataFrame({"date": timestamps, "value": values})
            path = Path(directory) / "weather.csv"
            frame.to_csv(path, index=False)

            series = load_series(self._config(path))

            self.assertEqual(len(series.timestamps), 10)
            self.assertFalse(series.timestamps.has_duplicates)

    def test_weather_rejects_conflicting_duplicate_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            timestamps = list(pd.date_range("2024-01-01", periods=10, freq="h"))
            timestamps.insert(4, timestamps[3])
            values = list(range(10))
            values.insert(4, 999)
            path = Path(directory) / "weather.csv"
            pd.DataFrame({"date": timestamps, "value": values}).to_csv(path, index=False)

            with self.assertRaisesRegex(ValueError, "conflicting rows"):
                load_series(self._config(path))

    def test_other_datasets_still_reject_identical_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            timestamps = list(pd.date_range("2024-01-01", periods=10, freq="h"))
            timestamps.insert(4, timestamps[3])
            values = list(range(10))
            values.insert(4, values[3])
            path = Path(directory) / "toy.csv"
            pd.DataFrame({"date": timestamps, "value": values}).to_csv(path, index=False)

            with self.assertRaisesRegex(ValueError, "timestamps must be unique"):
                load_series(self._config(path, name="toy"))

    def test_fingerprint_binds_values_missingness_scaler_and_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "series.csv"
            frame = pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=10, freq="h"),
                    "value": [0.0, 1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                }
            )
            frame.to_csv(path, index=False)
            first = dataset_fingerprint(load_series(self._config(path, name="toy")))
            second = dataset_fingerprint(load_series(self._config(path, name="toy")))
            self.assertEqual(first, second)
            self.assertEqual(len(first["digest"]), 64)

            frame.loc[8, "value"] = 80.0
            frame.to_csv(path, index=False)
            changed = dataset_fingerprint(load_series(self._config(path, name="toy")))
            self.assertNotEqual(first["digest"], changed["digest"])
            self.assertNotEqual(first["values_sha256"], changed["values_sha256"])

            frame.loc[8, "value"] = np.nan
            frame.to_csv(path, index=False)
            missing_changed = dataset_fingerprint(
                load_series(self._config(path, name="toy"))
            )
            self.assertNotEqual(
                first["missing_mask_sha256"], missing_changed["missing_mask_sha256"]
            )

            alternate = self._config(path, name="toy")
            alternate["split"] = {"train": 0.5, "val": 0.2, "test": 0.3}
            split_changed = dataset_fingerprint(load_series(alternate))
            self.assertNotEqual(
                first["boundaries"], split_changed["boundaries"]
            )
            self.assertNotEqual(first["digest"], split_changed["digest"])


if __name__ == "__main__":
    unittest.main()
