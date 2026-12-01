"""Ordered reference-to-recording coverage regressions."""
import math
import unittest


class CoverageTests(unittest.TestCase):
    def test_sparse_edge_and_tangency(self):
        from shape_coverage import ordered_coverage

        points = [(0., 0.), (0., 0.), (100., 0.)]
        stations = [(0., (0., 0.)), (50., (50., 10.)), (100., (100., 0.))]
        self.assertTrue(ordered_coverage(stations, points, 10.).fits)
        self.assertFalse(ordered_coverage(stations, points, 9.99).fits)
        self.assertIsNone(ordered_coverage(stations[:1], points, 10.).required_radius_m)

    def test_branch_order(self):
        from shape_coverage import ordered_coverage

        a = [(25 * (1 - math.cos(i * math.tau / 60)), 65 * math.sin(i * math.tau / 60))
             for i in range(1, 61)]
        b = [(-x, y) for x, y in a]
        start, finish = [(-95., 0.), (0., 0.)], [(95., 0.)]
        reference = start + a + b + finish
        stations = list(enumerate(reference))
        self.assertTrue(ordered_coverage(stations, reference, 10.).fits)
        for branches in (b + a, a + a):
            self.assertFalse(ordered_coverage(stations, start + branches + finish, 10.).fits)

    def test_local_gap(self):
        from shape_coverage import ordered_coverage

        stations = [(float(x), (float(x), 20. if x == 16 else 0.)) for x in range(0, 33, 8)]
        report = ordered_coverage(stations, [(0., 0.), (32., 0.)], 10.)
        self.assertEqual((report.first_failed_m, report.longest_failed_m), (16., 8.))
        self.assertEqual((report.failed_start_m, report.failed_end_m), (12., 20.))
