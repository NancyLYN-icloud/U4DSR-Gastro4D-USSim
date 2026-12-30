"""Tests of the standalone equations, using only invented inputs."""

import math
import unittest
from statistics import NormalDist

from scripts.phase_example import (
    Frame, circular_error, expected_loss, predict, reliability, timing_scores,
)


class PhaseTransferTests(unittest.TestCase):
    def test_clip_before_median_and_average_durations(self):
        result = predict([(0, 0.4, 4), (4, 8.5, 10)], [40, 41, 43, 45, 48.75, 50])
        self.assertEqual(result.period, 5)
        self.assertEqual(result.peaks, (0.2, 0.75))
        self.assertEqual(result.target, 0.475)
        self.assertEqual(result.frames[1], Frame(0, 0, 0.2, 0.475))
        self.assertEqual(result.frames[2], Frame(0, 0, 0.6, 0.7375))
        self.assertEqual(result.frames[3], Frame(1, 1, 0.0, 0.0))
        self.assertEqual(result.frames[4], Frame(1, 1, 0.75, 0.475))
        self.assertEqual(result.frames[-1], Frame(1, 1, 0.0, 0.0))

    def test_exact_half_indices_round_to_even(self):
        cycles = [(0, 0.3, 1), (1, 1.6, 2), (2, 2.95, 3)]
        result = predict(cycles, [10, 11, 12, 13, 14, 15])
        self.assertEqual(result.peaks[-1], 0.8)
        self.assertEqual([f.monitor for f in result.frames], [0, 0, 1, 2, 2, 2])
        self.assertEqual(result.target, 0.6)

    def test_partial_final_interval_and_unobserved_intermediate_interval(self):
        result = predict([(0, 1, 4), (4, 7, 8)], [21, 29, 30, 30.5, 31])
        self.assertEqual(result.interval_count, 3)
        self.assertEqual(result.frames[1], Frame(2, 1, 0.0, 0.0))
        self.assertAlmostEqual(result.frames[2].warped, 1 / 3)
        self.assertEqual(result.frames[3], Frame(2, 1, 0.75, 0.5))
        self.assertEqual(result.frames[4], Frame(2, 1, 0.0, 0.0))

    def test_one_interval_selects_first_monitor_even_when_truncated(self):
        result = predict([(0, 1, 4), (4, 7, 8)], [12, 12.5, 14])
        self.assertEqual(result.interval_count, 1)
        self.assertEqual(result.frames[1], Frame(0, 0, 0.25, 0.5))

    def test_identity_and_exact_decimal_interval_count(self):
        for cycles in ([(0, 0.03, 0.1)], [(0, 0.03, 0.1), (0.1, 0.13, 0.2)]):
            result = predict(cycles, [0.1, 0.15, 0.2, 0.28, 0.3, 0.4])
            self.assertEqual(result.interval_count, 3)
            self.assertEqual([f.linear for f in result.frames], [0, 0.5, 0, 0.8, 0, 0])
            self.assertTrue(all(f.linear == f.warped for f in result.frames))

    def test_undefined_timing(self):
        for cycles in ([], [(1, 1, 2)], [(0, 2, 1)], [(0, None, 2)],
                       [(0, 1, 2), (1, 2, 3)]):
            with self.subTest(cycles=cycles), self.assertRaises(ValueError):
                predict(cycles, [0, 1])
        for times in ([], [1], [1, 1], [2, 1], [0, math.nan], [0, math.inf]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                predict([(0, 1, 2)], times)


class ScoringTests(unittest.TestCase):
    def test_circular_distance(self):
        self.assertAlmostEqual(circular_error(0.99, 0.01), 0.02)
        self.assertEqual(circular_error(1, 0), 0)
        self.assertEqual(circular_error(0.75, 0.25), 0.5)
        with self.assertRaises(ValueError):
            circular_error(math.nan, 0)

    def test_equal_elapsed_thirds_before_pairwise_exclusions(self):
        # Retained timestamps by third are [2], [3, 4], [6, 8, 9].
        times = [0, 1, 2, 3, 4, 5, 6, 8, 9]
        a = [None, 0.5, 0.3, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]
        b = [0.5, None, 0.0, 0.1, 0.3, 0.5, 0.0, 0.0, 0.3]
        truth = [0, 0, 0, 0, 0, None, 0, 0, 0]
        linear, warped = timing_scores(times, a, b, truth)
        self.assertAlmostEqual(linear, 0.1)
        self.assertAlmostEqual(warped, 0.1)

    def test_empty_third_and_mismatched_inputs(self):
        self.assertIsNone(timing_scores([0, 1, 3], [0, None, 0], [0] * 3, [0] * 3))
        with self.assertRaises(ValueError):
            timing_scores([0, 1, 3], [0, 1], [0] * 3, [0] * 3)


class ObservationTests(unittest.TestCase):
    def test_reliability(self):
        valid = dict(has_contour=True, valid_pose=True)
        self.assertEqual(reliability(1, 0, 0, **valid), 0.5)
        self.assertAlmostEqual(reliability(1, None, 0, **valid), 2 / 3)
        self.assertEqual(reliability(None, 0, 1, **valid), 0.5)
        self.assertEqual(reliability(0, None, None, **valid), 0.2)
        self.assertEqual(reliability(None, None, 1, **valid), 1)
        self.assertIsNone(reliability(None, None, None, **valid))
        self.assertIsNone(reliability(1, 1, 1, has_contour=False, valid_pose=True))
        self.assertIsNone(reliability(1, 1, 1, has_contour=True, valid_pose=False))
        for bad in (-0.1, math.nan, 1.01):
            with self.assertRaises(ValueError):
                reliability(bad, None, None, **valid)

    def test_quantiles_wrap_before_the_loss_and_have_equal_weight(self):
        nodes = []

        def squared(phase):
            nodes.append(phase)
            return phase ** 2

        value = expected_loss(0.02, 0.05, squared)
        self.assertEqual(len(nodes), 7)
        self.assertGreater(nodes[0], 0.9)
        self.assertAlmostEqual(nodes[3], 0.02)
        for i, phase in enumerate(nodes):
            self.assertTrue(0 <= phase < 1)
            z = ((phase if phase < 0.5 else phase - 1) - 0.02) / 0.05
            self.assertAlmostEqual(NormalDist().cdf(z), (2 * i + 1) / 14)
        self.assertAlmostEqual(value, sum(p ** 2 for p in nodes) / 7)

    def test_invalid_phase_scale(self):
        for scale in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                expected_loss(0.2, scale, abs)


if __name__ == "__main__":
    unittest.main()
