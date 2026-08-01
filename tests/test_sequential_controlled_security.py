from __future__ import annotations

import unittest

from heart.sequential_evidence import SequentialEvidence


class AnytimeEvidenceTests(unittest.TestCase):
    def test_repeated_looks_spend_alpha(self) -> None:
        evidence = SequentialEvidence(
            lookback=2,
            clip_bound=1.0,
            windows=(2,),
            min_samples=1,
        )
        evidence.update(0.0, 0.0, timestamp=1)
        first = evidence.update(0.0, 0.0, timestamp=2).windows[0]
        second = evidence.update(0.0, 0.0, timestamp=3).windows[0]

        first_radius = first.forecastability.upper - first.forecastability.mean
        second_radius = second.forecastability.upper - second.forecastability.mean
        self.assertGreater(second_radius, first_radius)


if __name__ == "__main__":
    unittest.main()
