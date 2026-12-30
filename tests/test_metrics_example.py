"""Analytic checks with invented coordinates, independent of the study data."""

import math
import unittest

from scripts.metrics_example import (
    Registration, SurfaceMetrics, displacement_epe, surface_metrics, temporal_jitter,
)

TRIANGLE = [(0, 0, 0), (4, 0, 0), (0, 4, 0)]
MAP = Registration((0, 1, 2), (0.5, 0.25, 0.25))


def plane(height):
    return [(x, y, height) for x, y, _ in TRIANGLE]


class SurfaceTests(unittest.TestCase):
    def test_normal_translation(self):
        self.assertEqual(surface_metrics(TRIANGLE, plane(3)), SurfaceMetrics(18, 3, 3))
        self.assertEqual(surface_metrics(TRIANGLE, TRIANGLE[::-1]), SurfaceMetrics(0, 0, 0))

    def test_directional_percentiles_and_unequal_sample_counts(self):
        # Directed distances [0] and [0, 10]. Pooling would change every metric.
        a, b = [(0, 0, 0)], [(0, 0, 0), (6, 8, 0)]
        expected = SurfaceMetrics(50, 9.5, 2.5)
        self.assertEqual(surface_metrics(a, b), expected)
        self.assertEqual(surface_metrics(b, a), expected)

    def test_jitter_skips_closure_and_uses_population_sd(self):
        self.assertEqual(temporal_jitter([plane(0), plane(1), plane(4)]), 1.0)
        self.assertEqual(temporal_jitter([plane(0), plane(2), plane(4)]), 0.0)
        self.assertEqual(temporal_jitter([plane(0), plane(2)]), 0.0)

    def test_empty_or_invalid_surfaces(self):
        for bad in ([], [(1, 2)], [(1, 2, math.nan)], [(math.inf, 0, 0)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                surface_metrics(TRIANGLE, bad)
        for phases in ([], [TRIANGLE], [[], TRIANGLE]):
            with self.subTest(phases=phases), self.assertRaises(ValueError):
                temporal_jitter(phases)


class DisplacementTests(unittest.TestCase):
    def test_zero_jitter_with_nonzero_displacement_error(self):
        static = [TRIANGLE] * 3
        reference = [[(1, 1, z)] for z in (0, 1, 3)]
        self.assertEqual(temporal_jitter(static), 0.0)
        # Excluding the reference phase gives (1 + 3) / 2.
        self.assertEqual(displacement_epe(static, reference, [MAP]), 2.0)

    def test_constant_registration_offset_cancels_under_translation(self):
        moving = [plane(z) for z in (0, 2, 5)]
        reference = [[(3, -2, z)] for z in (7, 9, 12)]
        self.assertEqual(displacement_epe(moving, reference, [MAP]), 0.0)

    def test_fixed_weights_under_nonuniform_motion(self):
        # Only vertex 2 rises. The mapped point moves by one quarter of its rise.
        moved = [(0, 0, 0), (4, 0, 0), (0, 4, 8)]
        reference = [[(1, 1, 0)], [(1, 1, 2)]]
        self.assertEqual(displacement_epe([TRIANGLE, moved], reference, [MAP]), 0.0)
        wrong = Registration((0, 1, 2), (0.25, 0.25, 0.5))
        self.assertEqual(displacement_epe([TRIANGLE, moved], reference, [wrong]), 2.0)

    def test_mean_over_points_and_phases(self):
        both = [MAP, Registration((0, 1, 2), (0, 1, 0))]
        reference = [[(1, 1, z), (4, 0, 0)] for z in (0, 1, 3)]
        self.assertEqual(displacement_epe([TRIANGLE] * 3, reference, both), 1.0)

    def test_undefined_motion_or_invalid_map(self):
        meshes, reference = [TRIANGLE] * 2, [[(1, 1, 0)]] * 2
        for args in (
            ([], [], []), (meshes, reference, []),
            (meshes[:1], reference[:1], [MAP]), (meshes, reference[:1], [MAP]),
            (meshes, [[], []], [MAP]), ([TRIANGLE, TRIANGLE[:2]], reference, [MAP]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                displacement_epe(*args)
        for bad in (Registration((0, 1, 3), MAP.weights),
                    Registration((0, 1, -1), MAP.weights),
                    Registration((0, 0, 1), MAP.weights),
                    Registration(MAP.triangle, (0, 0, 0)),
                    Registration(MAP.triangle, (0.5, -0.5, 1)),
                    Registration(MAP.triangle, (0, 0, math.nan))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                displacement_epe(meshes, reference, [bad])


if __name__ == "__main__":
    unittest.main()
