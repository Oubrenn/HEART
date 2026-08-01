"""Focused tests for controlled generators and causal interventions."""

from __future__ import annotations

import unittest

import torch

from interventions import (
    history_destruction,
    innovation_burst,
    missing_block,
    recurring_regime,
    regime_shift,
)
from synthetic import (
    Regime,
    SwitchAR,
    SwitchVAR,
    build_ar_regime,
    generate_matched_error_pair,
)


class RegimeScheduleTests(unittest.TestCase):
    def test_ar_mechanisms_match_the_controlled_design(self) -> None:
        revise = build_ar_regime(12, Regime.REVISE, shift_time=5)
        torch.testing.assert_close(revise.coefficient[:5], torch.full((5,), 0.8))
        torch.testing.assert_close(revise.coefficient[5:], torch.full((7,), -0.8))

        recurring = build_ar_regime(
            12, Regime.RECURRING, shift_time=4, recovery_time=9
        )
        torch.testing.assert_close(recurring.coefficient[:4], torch.full((4,), 0.8))
        torch.testing.assert_close(recurring.coefficient[4:9], torch.full((5,), -0.8))
        torch.testing.assert_close(recurring.coefficient[9:], torch.full((3,), 0.8))

        abstain = build_ar_regime(12, Regime.ABSTAIN, noise_scale=0.6)
        self.assertTrue(bool((abstain.coefficient == 0).all()))
        stable_variance = 0.6**2 / (1.0 - 0.8**2)
        self.assertAlmostEqual(abstain.innovation_scale[0].item() ** 2, stable_variance, places=5)

        transient = build_ar_regime(
            12,
            Regime.TRANSIENT,
            shift_time=5,
            burst_duration=3,
            burst_multiplier=4,
        )
        torch.testing.assert_close(transient.innovation_scale[:5], torch.full((5,), 0.6))
        torch.testing.assert_close(transient.innovation_scale[5:8], torch.full((3,), 2.4))
        torch.testing.assert_close(transient.innovation_scale[8:], torch.full((4,), 0.6))

    def test_ar_strength_continuously_controls_each_mechanism(self) -> None:
        weak = build_ar_regime(12, Regime.REVISE, shift_time=5, strength=0.25)
        torch.testing.assert_close(weak.coefficient[5:], torch.full((7,), 0.4))

        abstain = build_ar_regime(12, Regime.ABSTAIN, strength=0.5)
        torch.testing.assert_close(abstain.coefficient, torch.full((12,), 0.4))
        stable_variance = 0.6**2 / (1.0 - 0.8**2)
        resulting_variance = abstain.innovation_scale[0].item() ** 2 / (1.0 - 0.4**2)
        self.assertAlmostEqual(resulting_variance, stable_variance, places=5)

        transient = build_ar_regime(
            12,
            Regime.TRANSIENT,
            shift_time=5,
            burst_duration=2,
            burst_multiplier=4.0,
            strength=0.5,
        )
        torch.testing.assert_close(transient.innovation_scale[5:7], torch.full((2,), 1.5))


class SyntheticGeneratorTests(unittest.TestCase):
    def test_switch_ar_is_batched_reproducible_and_finite(self) -> None:
        generator = SwitchAR(length=40, burn_in=8)
        first = generator.generate(regime="recurring", n_streams=30, seed=17)
        second = generator.generate(regime="recurring", n_streams=30, seed=17)
        self.assertEqual(first.target.shape, (30, 40, 1))
        self.assertEqual(first.parameters["coefficient"].shape, (40,))
        self.assertTrue(bool(torch.isfinite(first.target).all()))
        torch.testing.assert_close(first.target, second.target)

    def test_switch_var_tracks_cross_channel_and_context_mechanisms(self) -> None:
        generator = SwitchVAR(
            n_channels=3,
            context_dim=2,
            length=36,
            burn_in=8,
        )
        stream = generator.generate(
            regime=Regime.RECURRING,
            n_streams=5,
            seed=19,
            shift_time=10,
            recovery_time=25,
        )
        self.assertEqual(stream.target.shape, (5, 36, 3))
        self.assertEqual(stream.context.shape, (5, 36, 2))
        self.assertEqual(stream.parameters["transition"].shape, (36, 3, 3))
        self.assertEqual(stream.parameters["context_matrix"].shape, (3, 2))
        torch.testing.assert_close(
            stream.parameters["transition"][0],
            stream.parameters["transition"][-1],
        )
        self.assertFalse(
            torch.allclose(
                stream.parameters["transition"][0],
                stream.parameters["transition"][12],
            )
        )
        self.assertTrue(bool(torch.isfinite(stream.target).all()))

    def test_var_strength_interpolates_transition_and_preserves_marginal_scale(self) -> None:
        generator = SwitchVAR(
            n_channels=2,
            context_dim=1,
            length=24,
            burn_in=4,
        )
        weak = generator.generate(
            regime=Regime.REVISE,
            seed=7,
            shift_time=8,
            strength=0.5,
        )
        expected = 0.5 * (generator.base_transition + generator.shifted_transition)
        torch.testing.assert_close(weak.parameters["transition"][8], expected)
        self.assertAlmostEqual(float(weak.parameters["strength"]), 0.5)

        abstain = generator.build_schedule(
            24,
            Regime.ABSTAIN,
            shift_time=8,
            strength=0.5,
        )
        torch.testing.assert_close(
            abstain.transition[8], 0.5 * generator.base_transition
        )
        self.assertTrue(bool(torch.isfinite(abstain.innovation_cholesky).all()))

    def test_matched_errors_have_identical_empirical_marginals(self) -> None:
        pair = generate_matched_error_pair((4, 256, 2), seed=23)
        torch.testing.assert_close(
            pair.structured.sort(dim=1).values,
            pair.order_destroyed.sort(dim=1).values,
        )
        structured_lag = (
            pair.structured[:, 1:] * pair.structured[:, :-1]
        ).mean().abs()
        shuffled_lag = (
            pair.order_destroyed[:, 1:] * pair.order_destroyed[:, :-1]
        ).mean().abs()
        self.assertGreater(structured_lag.item(), shuffled_lag.item())


class InterventionTests(unittest.TestCase):
    def setUp(self) -> None:
        time = torch.arange(20, dtype=torch.float32)
        self.series = torch.stack((time, 2 * time + 1), dim=-1)

    def test_regime_shift_is_local_and_non_mutating(self) -> None:
        original = self.series.clone()
        shifted = regime_shift(self.series, 8, duration=5, strength=0.4)
        torch.testing.assert_close(self.series, original)
        torch.testing.assert_close(shifted[:8], original[:8])
        torch.testing.assert_close(shifted[13:], original[13:])
        self.assertFalse(torch.allclose(shifted[8:13], original[8:13]))

    def test_innovation_burst_is_seeded_and_prefix_scaled(self) -> None:
        first = innovation_burst(self.series, 7, duration=4, seed=29)
        second = innovation_burst(self.series, 7, duration=4, seed=29)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(first[:7], self.series[:7])
        torch.testing.assert_close(first[11:], self.series[11:])
        self.assertFalse(torch.allclose(first[7:11], self.series[7:11]))

    def test_history_destruction_draws_only_from_revealed_prefix(self) -> None:
        destroyed = history_destruction(self.series, 8, duration=5, seed=31)
        torch.testing.assert_close(destroyed[:8], self.series[:8])
        torch.testing.assert_close(destroyed[13:], self.series[13:])
        for channel in range(self.series.shape[-1]):
            allowed = set(self.series[:8, channel].tolist())
            self.assertTrue(
                all(value in allowed for value in destroyed[8:13, channel].tolist())
            )

    def test_missing_block_returns_exact_mask(self) -> None:
        missing, mask = missing_block(
            self.series, 6, duration=4, channels=[1], return_mask=True
        )
        self.assertTrue(bool(torch.isnan(missing[6:10, 1]).all()))
        self.assertFalse(bool(torch.isnan(missing[:, 0]).any()))
        self.assertEqual(mask.sum().item(), 4)
        torch.testing.assert_close(missing[:6], self.series[:6])

    def test_recurring_regime_restores_original_a_regime(self) -> None:
        recurring = recurring_regime(self.series, 5, strength=0.3)
        recovery = 5 + (len(self.series) - 5) // 2
        torch.testing.assert_close(recurring[:5], self.series[:5])
        self.assertFalse(
            torch.allclose(recurring[5:recovery], self.series[5:recovery])
        )
        torch.testing.assert_close(recurring[recovery:], self.series[recovery:])


if __name__ == "__main__":
    unittest.main()
