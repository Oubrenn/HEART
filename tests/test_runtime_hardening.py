from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn

from data.reveal_queue import DelayedRevealQueue
from heart.action_policy import HeartActionPolicy
from heart.forecast_states import ForecastStates
from heart.online_updater import HEARTOnlineUpdater
from heart.sequential_evidence import (
    EvidenceConclusion,
    EvidenceSummary,
)
from models import ForecastDistribution
from training import (
    CHECKPOINT_FORMAT_VERSION,
    PretrainResult,
    build_model_pair,
    load_checkpoint,
    save_checkpoint,
)


def _assert_nested_equal(
    case: unittest.TestCase, actual: object, expected: object
) -> None:
    if isinstance(expected, torch.Tensor):
        case.assertIsInstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected)
    elif isinstance(expected, dict):
        case.assertIsInstance(actual, dict)
        case.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            _assert_nested_equal(case, actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        case.assertIsInstance(actual, type(expected))
        case.assertEqual(len(actual), len(expected))
        for actual_item, expected_item in zip(actual, expected):
            _assert_nested_equal(case, actual_item, expected_item)
    else:
        case.assertEqual(actual, expected)


def _write_checkpoint(path: Path) -> None:
    challenger, reference, model_kwargs, reference_kwargs = build_model_pair(
        model_config={"name": "probabilistic_dlinear", "moving_avg": 3},
        lookback=4,
        horizon=2,
        channels=1,
        context_features=1,
    )
    result = PretrainResult(
        challenger=challenger,
        reference=reference,
        model_kwargs=model_kwargs,
        reference_kwargs=reference_kwargs,
        calibration={"clip_bound": 2.0},
        metrics={"val_nll_q": 1.0},
    )
    save_checkpoint(
        path,
        result,
        dataset_name="toy",
        model_name="probabilistic_dlinear",
        lookback=4,
        horizon=2,
        columns=("value",),
        seed=7,
        dataset_fingerprint="sha256:dataset",
        config_fingerprint="sha256:config",
    )


class CheckpointHardeningTests(unittest.TestCase):
    def test_round_trip_validates_fingerprints_and_loads_on_cpu_first(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            _write_checkpoint(path)
            real_load = torch.load
            calls: list[dict[str, object]] = []

            def observing_load(*args: object, **kwargs: object) -> object:
                calls.append(dict(kwargs))
                return real_load(*args, **kwargs)

            with mock.patch("training.torch.load", side_effect=observing_load):
                _, _, payload = load_checkpoint(
                    path,
                    device="cpu",
                    expected_dataset_fingerprint="sha256:dataset",
                    expected_config_fingerprint="sha256:config",
                )

            self.assertEqual(payload["format_version"], CHECKPOINT_FORMAT_VERSION)
            self.assertEqual(
                calls,
                [
                    {"map_location": "cpu", "weights_only": True},
                    {"map_location": "cpu", "weights_only": True},
                ],
            )
            with self.assertRaisesRegex(ValueError, "dataset fingerprint does not match"):
                load_checkpoint(
                    path,
                    device="cpu",
                    expected_dataset_fingerprint="sha256:different",
                )

    def test_invalid_dimensions_are_rejected_before_model_construction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            valid_path = Path(directory) / "valid.pt"
            invalid_path = Path(directory) / "invalid.pt"
            _write_checkpoint(valid_path)
            payload = torch.load(valid_path, map_location="cpu", weights_only=True)
            payload["model_kwargs"]["channels"] = 1_000_000_000
            torch.save(payload, invalid_path)

            with mock.patch(
                "training.build_forecaster",
                side_effect=AssertionError("real model construction must not run"),
            ) as constructor:
                with self.assertRaisesRegex(ValueError, "channels"):
                    load_checkpoint(invalid_path, device="cpu")
            constructor.assert_not_called()

    def test_schema_file_tensor_and_parameter_limits_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            malformed_path = Path(directory) / "malformed.pt"
            _write_checkpoint(path)

            with self.assertRaisesRegex(ValueError, "file exceeds"):
                load_checkpoint(
                    path,
                    device="cpu",
                    max_file_bytes=path.stat().st_size - 1,
                )
            with self.assertRaisesRegex(ValueError, "tensor storage"):
                load_checkpoint(path, device="cpu", max_tensor_bytes=1)
            with self.assertRaisesRegex(ValueError, "parameter limit"):
                load_checkpoint(path, device="cpu", max_parameters=1)

            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["unexpected"] = "not allowed"
            torch.save(payload, malformed_path)
            with self.assertRaisesRegex(ValueError, "schema mismatch"):
                load_checkpoint(malformed_path, device="cpu")


class ConstantForecaster(nn.Module):
    def __init__(self, value: float, *, reference: bool = False) -> None:
        super().__init__()
        self.location = nn.Parameter(torch.tensor(float(value)))
        self.reference = reference

    def predict_dist(
        self,
        history: torch.Tensor | None,
        context: torch.Tensor | None = None,
    ) -> ForecastDistribution:
        if self.reference and history is not None:
            raise ValueError("reference may not receive history")
        source = context if context is not None else history
        if source is None:
            raise ValueError("an input is required")
        horizon = context.shape[1] if context is not None else 1
        mean = self.location.expand(source.shape[0], horizon, 1)
        return ForecastDistribution(mean=mean, scale=torch.ones_like(mean))


class ReviseEvidence:
    def __init__(self) -> None:
        self.updates: list[tuple[float, float, object]] = []

    def update(
        self, d_f: float, d_v: float, *, timestamp: object
    ) -> EvidenceSummary:
        self.updates.append((d_f, d_v, timestamp))
        return self.summary()

    def summary(self) -> EvidenceSummary:
        return EvidenceSummary(
            count=len(self.updates),
            windows=(),
            forecastability=EvidenceConclusion.POSITIVE,
            validity=EvidenceConclusion.POSITIVE,
            utility_margin_f=0.0,
            utility_margin_v=0.0,
        )


class FaultInjectingBuffer:
    def __init__(self) -> None:
        self.fail = True
        self.values: list[tuple[object, torch.Tensor, torch.Tensor]] = []

    def append(
        self, timestamp: object, value: torch.Tensor, context: torch.Tensor
    ) -> None:
        self.values.append((timestamp, value.detach().clone(), context.detach().clone()))
        torch.rand(1)
        if self.fail:
            raise RuntimeError("injected buffer failure")


class OnlineTransactionTests(unittest.TestCase):
    def test_late_failure_restores_the_entire_step_and_allows_retry(self) -> None:
        states = ForecastStates(
            ConstantForecaster(3.0),
            ConstantForecaster(1.0),
            ConstantForecaster(2.0, reference=True),
        )
        queue = DelayedRevealQueue()
        evidence = ReviseEvidence()
        buffer = FaultInjectingBuffer()
        q_optimizer = torch.optim.Adam(states.challenger.parameters(), lr=0.1)
        r_optimizer = torch.optim.Adam(states.reference.parameters(), lr=0.1)
        updater = HEARTOnlineUpdater(
            states,
            queue,
            evidence,  # type: ignore[arg-type]
            HeartActionPolicy(),
            challenger_optimizer=q_optimizer,
            reference_optimizer=r_optimizer,
            update_steps=1,
            revealed_buffer=buffer,
        )
        history = torch.zeros(1, 2, 1)
        context = torch.zeros(1, 1, 1)
        updater.issue(origin=0, history=history, context=context, target_times=(0,))
        states.challenger.location.grad = torch.tensor(7.0)
        states.reference.location.grad = torch.tensor(-8.0)

        model_before = {
            "p": deepcopy(states.deployed.state_dict()),
            "q": deepcopy(states.challenger.state_dict()),
            "r": deepcopy(states.reference.state_dict()),
        }
        optimizer_before = {
            "q": deepcopy(q_optimizer.state_dict()),
            "r": deepcopy(r_optimizer.state_dict()),
        }
        rng_before = torch.get_rng_state().clone()

        with self.assertRaisesRegex(RuntimeError, "injected buffer failure"):
            updater.step(current_time=0, target=torch.tensor([0.0]))

        _assert_nested_equal(self, states.deployed.state_dict(), model_before["p"])
        _assert_nested_equal(self, states.challenger.state_dict(), model_before["q"])
        _assert_nested_equal(self, states.reference.state_dict(), model_before["r"])
        _assert_nested_equal(self, q_optimizer.state_dict(), optimizer_before["q"])
        _assert_nested_equal(self, r_optimizer.state_dict(), optimizer_before["r"])
        torch.testing.assert_close(states.challenger.location.grad, torch.tensor(7.0))
        torch.testing.assert_close(states.reference.location.grad, torch.tensor(-8.0))
        torch.testing.assert_close(torch.get_rng_state(), rng_before)
        self.assertEqual(states.revision_count, 0)
        self.assertEqual(len(evidence.updates), 0)
        self.assertEqual(buffer.values, [])
        self.assertEqual(queue.pending_times, (0,))
        self.assertEqual(len(queue), 1)

        buffer.fail = False
        result = updater.step(current_time=0, target=torch.tensor([0.0]))
        self.assertEqual(result.update_steps_q, 1)
        self.assertEqual(result.update_steps_r, 1)
        self.assertEqual(states.revision_count, 1)
        self.assertEqual(len(evidence.updates), 1)
        self.assertEqual(len(buffer.values), 1)
        self.assertEqual(len(queue), 0)


if __name__ == "__main__":
    unittest.main()
