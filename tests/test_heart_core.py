from __future__ import annotations

import math
import unittest
from dataclasses import dataclass

import torch
from torch import nn

from data.marginal_buffer import MarginalBuffer
from data.reveal_queue import DelayedRevealQueue
from heart.action_policy import HeartAction, HeartActionPolicy
from heart.forecast_states import ForecastStates
from heart.history_ablation import (
    ConditionalRandomizationSampler,
    ContextOnlyReferenceBuilder,
)
from heart.online_updater import HEARTOnlineUpdater, PHASE_ORDER
from heart.proper_scores import gaussian_crps, gaussian_nll
from heart.sequential_evidence import (
    EvidenceConclusion,
    EvidenceSummary,
    SequentialEvidence,
    windows_from_lookback,
)


@dataclass(frozen=True)
class Distribution:
    mean: torch.Tensor
    scale: torch.Tensor

    def detach(self) -> "Distribution":
        return Distribution(self.mean.detach(), self.scale.detach())

    def select_horizon(self, index: int) -> "Distribution":
        return Distribution(
            self.mean[:, index : index + 1],
            self.scale[:, index : index + 1],
        )


class ConstantForecaster(nn.Module):
    def __init__(self, value: float, reference: bool = False) -> None:
        super().__init__()
        self.location = nn.Parameter(torch.tensor(float(value)))
        self.reference_only = reference

    def predict_dist(
        self,
        history: torch.Tensor | None,
        context: torch.Tensor | None = None,
    ) -> Distribution:
        if self.reference_only and history is not None:
            raise ValueError("reference history leak")
        source = context if context is not None else history
        if source is None:
            raise ValueError("one input is required")
        batch = source.shape[0]
        horizon = context.shape[1] if context is not None else 1
        mean = self.location.expand(batch, horizon, 1)
        return Distribution(mean=mean, scale=torch.ones_like(mean))


class FixedReviseEvidence:
    def __init__(self) -> None:
        self.updates: list[tuple[float, float, object]] = []

    def _summary(self) -> EvidenceSummary:
        return EvidenceSummary(
            count=len(self.updates),
            windows=(),
            forecastability=EvidenceConclusion.POSITIVE,
            validity=EvidenceConclusion.POSITIVE,
            utility_margin_f=0.0,
            utility_margin_v=0.0,
        )

    def update(self, d_f: float, d_v: float, *, timestamp: object) -> EvidenceSummary:
        self.updates.append((d_f, d_v, timestamp))
        return self._summary()

    def summary(self) -> EvidenceSummary:
        return self._summary()


class TestProperScores(unittest.TestCase):
    def test_nll_matches_contract_and_crps_is_analytic(self) -> None:
        prediction = Distribution(
            mean=torch.zeros(1, 1, 1),
            scale=torch.ones(1, 1, 1),
        )
        target = torch.tensor([[[2.0]]])
        self.assertAlmostEqual(float(gaussian_nll(prediction, target)), 2.0)

        crps_at_mean = gaussian_crps(prediction, torch.zeros_like(target))
        expected = (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
        self.assertAlmostEqual(float(crps_at_mean), expected, places=6)


class TestHistoryAblation(unittest.TestCase):
    def test_context_only_builder_rejects_history_and_is_order_invariant(self) -> None:
        builder = ContextOnlyReferenceBuilder()
        context = torch.zeros(1, 3, 2)
        values = torch.tensor([[1.0, 4.0], [3.0, 2.0], [2.0, 3.0]])
        first = builder.build(context=context, revealed_buffer=values)
        second = builder.build(context=context, revealed_buffer=values.flip(0))
        torch.testing.assert_close(first, second)
        self.assertEqual(first.shape, (1, 3, 6))

        with self.assertRaisesRegex(ValueError, "current_history"):
            builder.build(
                context=context,
                revealed_buffer=values,
                current_history=torch.zeros(1, 5, 2),
            )

    def test_builder_uses_only_revealed_marginal_buffer(self) -> None:
        buffer = MarginalBuffer(channels=1, max_size=4)
        buffer.append(0, torch.tensor([2.0]), torch.tensor([0.0]))
        buffer.append(1, torch.tensor([4.0]), torch.tensor([1.0]))
        built = ContextOnlyReferenceBuilder().build(
            context=torch.zeros(1, 2, 1),
            revealed_buffer=buffer,
            current_history=None,
        )
        torch.testing.assert_close(built[..., 1], torch.full((1, 2), 3.0))
        torch.testing.assert_close(built[..., 2], torch.full((1, 2), 1.0))


class TestEvidenceAndQueue(unittest.TestCase):
    def test_windows_clipping_and_one_update_per_timestamp(self) -> None:
        self.assertEqual(windows_from_lookback(96), (24, 48, 96, 192))
        self.assertEqual(windows_from_lookback(36), (9, 18, 36, 72))
        evidence = SequentialEvidence(
            lookback=4,
            clip_bound=1.0,
            windows=(1,),
            min_samples=1,
        )
        evidence.update(20.0, -20.0, timestamp=7)
        self.assertEqual(evidence.observations, ((1.0,), (-1.0,)))
        with self.assertRaisesRegex(ValueError, "once"):
            evidence.update(0.0, 0.0, timestamp=7)
        with self.assertRaisesRegex(ValueError, "increasing"):
            evidence.update(0.0, 0.0, timestamp=6)

    def test_queue_detaches_clones_and_reveals_all_origins(self) -> None:
        queue = DelayedRevealQueue()
        raw = torch.tensor([[[1.0], [2.0]]], requires_grad=True)
        distribution = Distribution(raw, torch.ones_like(raw))
        queue.push(
            origin=0,
            pred_p=distribution,
            pred_q=distribution,
            pred_r=distribution,
            target_times=(5, 6),
        )
        with torch.no_grad():
            raw.add_(100.0)
        self.assertEqual(float(queue.peek(5)[0].pred_p.mean.item()), 1.0)

        other = Distribution(
            torch.tensor([[[3.0]]]),
            torch.ones(1, 1, 1),
        )
        queue.push(
            origin=4,
            pred_p=other,
            pred_q=other,
            pred_r=other,
            target_times=(5,),
        )
        revealed = queue.pop(5, torch.tensor([9.0]))
        self.assertEqual(len(revealed), 2)
        self.assertEqual({record.origin for record in revealed}, {0, 4})
        self.assertTrue(all(not record.pred_p.mean.requires_grad for record in revealed))

    def test_failed_pop_is_transactional_and_clock_is_monotonic(self) -> None:
        queue = DelayedRevealQueue()
        distribution = Distribution(torch.zeros(1, 1, 1), torch.ones(1, 1, 1))
        queue.push(
            origin=4,
            pred_p=distribution,
            pred_q=distribution,
            pred_r=distribution,
            target_times=(5,),
        )
        with self.assertRaisesRegex(ValueError, "target"):
            queue.pop(5, torch.zeros(2))
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue.pending_times, (5,))
        self.assertEqual(len(queue.pop(5, torch.zeros(1))), 1)
        with self.assertRaisesRegex(ValueError, "increasing"):
            queue.pop(4, torch.zeros(1))

    def test_queue_cannot_skip_and_strand_an_earlier_target(self) -> None:
        queue = DelayedRevealQueue()
        distribution = Distribution(torch.zeros(1, 2, 1), torch.ones(1, 2, 1))
        queue.push(
            origin=5,
            pred_p=distribution,
            pred_q=distribution,
            pred_r=distribution,
            target_times=(5, 6),
        )
        with self.assertRaisesRegex(ValueError, "skip"):
            queue.pop(6, torch.zeros(1))
        self.assertEqual(queue.pending_times, (5, 6))
        self.assertEqual(len(queue.pop(5, torch.zeros(1))), 1)
        self.assertEqual(len(queue.pop(6, torch.zeros(1))), 1)
        self.assertEqual(len(queue), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cpu_generator_can_drive_cuda_randomized_reference(self) -> None:
        buffer = MarginalBuffer(channels=1, max_size=4)
        buffer.append(0, torch.tensor([1.0]), torch.empty(0))
        sampler = ConditionalRandomizationSampler(lookback=3)
        draws = sampler.sample(
            context=torch.zeros(2, 1, 1, device="cuda"),
            revealed_buffer=buffer,
            num_samples=2,
            generator=torch.Generator().manual_seed(123),
        )
        self.assertEqual(draws.shape, (2, 2, 3, 1))
        self.assertEqual(draws.device.type, "cuda")


class TestOnlineOrder(unittest.TestCase):
    def test_hidden_label_is_score_only(self) -> None:
        states = ForecastStates(
            ConstantForecaster(3.0),
            ConstantForecaster(1.0),
            ConstantForecaster(2.0, reference=True),
        )
        evidence = SequentialEvidence(lookback=2, clip_bound=4.0, min_samples=1)
        buffer = MarginalBuffer(channels=1, max_size=4)
        updater = HEARTOnlineUpdater(
            states,
            DelayedRevealQueue(),
            evidence,
            HeartActionPolicy(),
            challenger_optimizer=torch.optim.SGD(states.challenger.parameters(), lr=0.1),
            reference_optimizer=torch.optim.SGD(states.reference.parameters(), lr=0.1),
            update_steps=1,
            revealed_buffer=buffer,
        )
        history = torch.zeros(1, 2, 1)
        context = torch.zeros(1, 1, 1)
        updater.issue(origin=0, history=history, context=context, target_times=(0,))
        q_before = states.challenger.location.detach().clone()
        r_before = states.reference.location.detach().clone()

        result = updater.step(
            current_time=0,
            target=torch.tensor([9.0]),
            history=history,
            context=context,
            label_available=False,
        )

        self.assertEqual(len(result.origin_scores), 1)
        self.assertIsNone(result.d_f)
        self.assertIsNone(result.d_v)
        self.assertEqual(result.action, HeartAction.MONITOR)
        self.assertEqual((result.update_steps_q, result.update_steps_r), (0, 0))
        self.assertEqual(len(evidence), 0)
        self.assertEqual(len(buffer), 0)
        torch.testing.assert_close(states.challenger.location, q_before)
        torch.testing.assert_close(states.reference.location, r_before)

    def test_from_pretrained_requires_reference_and_revise_is_atomic(self) -> None:
        model = ConstantForecaster(3.0)
        with self.assertRaisesRegex(ValueError, "context-only"):
            ForecastStates.from_pretrained(model)

        states = ForecastStates(
            ConstantForecaster(3.0),
            ConstantForecaster(1.0),
            ConstantForecaster(2.0, reference=True),
        )
        malformed = states.challenger_snapshot()
        malformed["location"] = torch.tensor(9.0)
        malformed["unexpected"] = torch.tensor(1.0)
        with self.assertRaises(RuntimeError):
            states.revise(malformed)
        self.assertAlmostEqual(float(states.deployed.location.detach()), 3.0)
        self.assertEqual(states.revision_count, 0)

    def test_revise_uses_preupdate_q_and_origins_are_averaged_once(self) -> None:
        states = ForecastStates(
            ConstantForecaster(3.0),
            ConstantForecaster(1.0),
            ConstantForecaster(2.0, reference=True),
        )
        queue = DelayedRevealQueue()
        evidence = FixedReviseEvidence()
        q_optimizer = torch.optim.SGD(states.challenger.parameters(), lr=0.1)
        r_optimizer = torch.optim.SGD(states.reference.parameters(), lr=0.1)
        updater = HEARTOnlineUpdater(
            states,
            queue,
            evidence,  # type: ignore[arg-type]
            HeartActionPolicy(),
            challenger_optimizer=q_optimizer,
            reference_optimizer=r_optimizer,
            update_steps=1,
        )
        history = torch.zeros(1, 2, 1)
        context = torch.zeros(1, 1, 1)
        updater.issue(
            origin=0,
            history=history,
            context=context,
            target_times=(0,),
        )

        # A second historical origin reaches the same true timestamp.
        extra = Distribution(torch.tensor([[[4.0]]]), torch.ones(1, 1, 1))
        queue.push(
            origin=-1,
            pred_p=extra,
            pred_q=Distribution(torch.tensor([[[2.0]]]), torch.ones(1, 1, 1)),
            pred_r=Distribution(torch.tensor([[[3.0]]]), torch.ones(1, 1, 1)),
            target_times=(0,),
            history=history,
            context=context,
            reference_context=context,
        )

        result = updater.step(
            current_time=0,
            target=torch.tensor([0.0]),
            history=history,
            context=context,
        )
        self.assertEqual(result.phase_order, PHASE_ORDER)
        self.assertEqual(result.action, HeartAction.REVISE)
        self.assertEqual(len(evidence.updates), 1)
        self.assertEqual(len(result.origin_scores), 2)
        self.assertAlmostEqual(
            evidence.updates[0][0],
            sum(item.d_f for item in result.origin_scores) / 2.0,
        )
        self.assertAlmostEqual(
            evidence.updates[0][1],
            sum(item.d_v for item in result.origin_scores) / 2.0,
        )
        self.assertEqual(result.update_steps_q, result.update_steps_r)

        # p copied q=1 before q's optimizer step; it does not track q afterward.
        self.assertAlmostEqual(float(states.deployed.location.detach()), 1.0, places=6)
        self.assertLess(float(states.challenger.location.detach()), 1.0)
        self.assertFalse(states.deployed.location.requires_grad)
        queued = queue.peek(1)
        self.assertAlmostEqual(float(queued[0].pred_p.mean), 1.0, places=6)
        self.assertAlmostEqual(
            float(queued[0].pred_q.mean),
            float(states.challenger.location.detach()),
            places=6,
        )

    def test_failed_reference_update_rolls_back_both_budgets(self) -> None:
        states = ForecastStates(
            ConstantForecaster(3.0),
            ConstantForecaster(1.0),
            ConstantForecaster(2.0, reference=True),
        )
        queue = DelayedRevealQueue()
        q_optimizer = torch.optim.SGD(states.challenger.parameters(), lr=0.1)
        r_optimizer = torch.optim.SGD(states.reference.parameters(), lr=0.1)

        def failing_loss(
            model: nn.Module,
            revealed: object,
            role: str,
        ) -> torch.Tensor:
            if role == "reference":
                raise RuntimeError("reference update failed")
            return model.location.square()

        updater = HEARTOnlineUpdater(
            states,
            queue,
            FixedReviseEvidence(),  # type: ignore[arg-type]
            HeartActionPolicy(),
            challenger_optimizer=q_optimizer,
            reference_optimizer=r_optimizer,
            update_steps=1,
            loss_builder=failing_loss,  # type: ignore[arg-type]
        )
        history = torch.zeros(1, 2, 1)
        context = torch.zeros(1, 1, 1)
        updater.issue(origin=0, history=history, context=context, target_times=(0,))
        q_before = states.challenger.location.detach().clone()
        r_before = states.reference.location.detach().clone()
        with self.assertRaisesRegex(RuntimeError, "reference update failed"):
            updater.step(current_time=0, target=torch.zeros(1))
        torch.testing.assert_close(states.challenger.location.detach(), q_before)
        torch.testing.assert_close(states.reference.location.detach(), r_before)
        self.assertIsNone(states.challenger.location.grad)
        self.assertIsNone(states.reference.location.grad)


if __name__ == "__main__":
    unittest.main()
