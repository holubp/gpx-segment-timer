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

    def test_nearby_twin_loops(self):
        from shape_coverage import ordered_coverage

        def loop(offset):
            return [(offset * i / 3, 0.) for i in range(1, 4)] + [
                (offset + 12 * math.sin(i * math.tau / 40),
                 55 * (1 - math.cos(i * math.tau / 40))) for i in range(1, 41)
            ] + [(offset * i / 3, 0.) for i in (2, 1, 0)]

        a, b = loop(10.), loop(-10.)
        approach, exit_path = [(-95., 0.), (0., 0.)], [(95., 0.)]
        stations = list(enumerate(approach + a + b + exit_path))
        for sequence in (b + a, a + a):
            result = ordered_coverage(stations, approach + sequence + exit_path, 10.)
            self.assertFalse(result.fits)
            self.assertAlmostEqual(result.required_radius_m, 20., delta=.15)

    def test_local_gap(self):
        from shape_coverage import ordered_coverage

        stations = [(float(x), (float(x), 20. if x == 16 else 0.)) for x in range(0, 33, 8)]
        report = ordered_coverage(stations, [(0., 0.), (32., 0.)], 10.)
        self.assertEqual((report.first_failed_m, report.longest_failed_m), (16., 8.))
        self.assertEqual((report.failed_start_m, report.failed_end_m), (12., 20.))

    def test_coverage_report_is_observational(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from test_shape_boundaries import ROOT, gpx

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / 'refs'
            refs.mkdir()
            (refs / 'line.gpx').write_text(gpx([range(0, 201, 5)]))
            (refs / 'alternate.gpx').write_text(gpx([range(0, 201, 5)]))
            recording = root / 'recorded.gpx'
            recording.write_text(gpx([range(-8, 211, 7)]))
            bundle = root / 'bundle.gpx'
            cmd = [sys.executable, '-B', str(ROOT / 'gpx-segment-timer.py'),
                   '-r', str(recording), '-f', str(refs),
                   '--export-gpx', '--export-gpx-file', str(bundle)]
            baseline = subprocess.run(cmd, capture_output=True, text=True, check=True)
            export = next(root.glob('bundle_*'))
            expected_gpx = export.read_bytes()
            report = subprocess.run([*cmd, '--report-ordered-coverage-m', '10'],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(report.stdout, baseline.stdout)
            self.assertEqual(export.read_bytes(), expected_gpx)
            self.assertEqual(report.stderr.count('required_radius_m=0.00'), 2)
            debug = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/debug_match_metrics.py'),
                                    str(export), '--report-ordered-coverage-m', '10',
                                    '--ref-segment', str(refs / 'alternate.gpx')],
                                   capture_output=True, text=True, check=True)
            self.assertEqual(debug.stdout.count('required_radius_m=0.00'), 2)
            self.assertEqual(debug.stdout.count('match_distance_m=199.78'), 2)

    def test_retry_policy_controls(self):
        from tools.evaluate_shape_recovery import generated_cases, evaluate, resample_timed_path

        for name, reference, recording, expected in generated_cases():
            for rate in ('1', '5', '10', '20', 'uneven'):
                with self.subTest(case=name, rate=rate):
                    result = evaluate(reference, resample_timed_path(recording, rate), 10.)
                    self.assertEqual(result['retry_eligible'], expected)
                    if name.startswith('retry'):
                        self.assertAlmostEqual(result['distance_m'], 280., delta=.4)
                        self.assertFalse(result['baseline_eligible'])

    def test_trial_excludes_reverse_only_pairs(self):
        from tools.evaluate_shape_recovery import evaluate_pairs
        rec = [(5, 0), (-5, 0), (110, 300), (105, 0), (95, 0)]
        self.assertEqual(evaluate_pairs([(0, 0), (100, 0)], rec, 10.), [])

    def test_trial_retains_overlapping_single_and_double_laps(self):
        from tools.evaluate_shape_recovery import generated_cases, evaluate_pairs

        cases = {name: (ref, rec) for name, ref, rec, _ in generated_cases()}
        square, _ = cases['one-lap']
        double, triple = cases['three-vs-two']
        singles = evaluate_pairs(square, triple, 10.)
        doubles = evaluate_pairs(double, triple, 10.)
        self.assertEqual(len([row for row in singles if row['retry_eligible']]), 3)
        self.assertEqual(len([row for row in doubles if row['retry_eligible']]), 2)
