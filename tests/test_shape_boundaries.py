"""Shape-mode boundary regressions through the CLI."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def gpx(parts):
    segments = []
    for part in parts:
        points = ''.join(f'<trkpt lat="0" lon="{x / 111320}"/>'
                         for x in part)
        segments.append(f'<trkseg>{points}</trkseg>')
    return '<gpx version="1.1" creator="test"><trk>' + ''.join(segments) + '</trk></gpx>'


def match(parts, reference=range(0, 201, 5), *options, recording_xml=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        refs = root / 'refs'
        refs.mkdir()
        (refs / 'straight.gpx').write_text(gpx([reference]))
        recorded = root / 'recorded.gpx'
        recorded.write_text(recording_xml if recording_xml is not None else gpx(parts))
        run = subprocess.run([sys.executable, '-B', str(ROOT / 'gpx-segment-timer.py'),
                              '-r', str(recorded), '-f', str(refs), *options],
                             capture_output=True, text=True, check=True)
    return [line.split() for line in run.stdout.splitlines() if line.startswith('match')]


class ShapeBoundaryTests(unittest.TestCase):
    def test_distant_fix_does_not_inflate_distance(self):
        rows = match([[-5, *range(0, 201, 5), 350]])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], '199.78')

    def test_explicit_break_blocks_shape(self):
        first = [-5, *range(0, 21, 5)]
        second = range(180, 206, 5)
        self.assertEqual(match([first, second]), [])
        self.assertEqual(len(match([[*first, *second]])), 1)

    def test_second_part_indices(self):
        second = range(-5, 206, 5)
        standalone = match([second], range(0, 201, 5), '-v')[0]
        shifted = match([[-1000, -900], second], range(0, 201, 5), '-v')[0]
        self.assertEqual([int(v) for v in shifted[2:8]],
                         [int(v) + 2 for v in standalone[2:8]])
        self.assertEqual(shifted[8:], standalone[8:])

    def test_terminal_sample_is_a_candidate(self):
        points = list(range(0, 201, 40))
        rows = match([points], points)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows, match([[*points, 240]], points))

    def test_sparse_crossings_between_outside_samples(self):
        rows = match([[-20, 20, 100, 180, 220]])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], '199.78')

    def test_prefer_forward_crossings(self):
        from test_shape_performance import timer

        points = [{'lat': 0., 'lon': x / 111320} for x in (-5, 5, -5, 5)]
        crossings = timer.find_line_crossings(points, (0., 0.), (1., 0.), 0, 4, 0., 4.)
        chosen = timer.prefer_forward_crossings(points, crossings, (0., 0.), (1., 0.), 0.)
        self.assertEqual([event['idx0'] for event in chosen], [0, 2])

    def test_single_passage_eligibility(self):
        from test_shape_performance import timer

        def points(xs):
            return [{'lat': 0., 'lon': x / 111320} for x in xs]

        self.assertTrue(timer.single_passage_eligible(points(range(0, 201, 5)), 20., .1))
        self.assertFalse(timer.single_passage_eligible(points([0, 100, 0, 100, 200]), 20., .1))

    def test_final_scores_describe_clipped_interval(self):
        rows = match([[-10, *range(0, 201, 5), 210]], range(0, 201, 5), '-v')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][12], '0.00')

    def test_strict_envelope_on_final_window(self):
        from test_shape_performance import timer

        self.assertTrue(timer.envelope_window_failure(
            [0., 0., 9., 9., 9., 0., 0.], [0., 5., 10., 15., 20., 25., 30.],
            5., (2, 100.), 0, 15., .2))

    def test_interval_endpoints(self):
        import datetime
        from test_shape_performance import timer

        now = datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)
        points = [{'lat': 0., 'lon': x / 111320, 'time': now} for x in (0, 20, 40)]
        start = dict(idx0=0, idx1=1, fraction=.25, time=now)
        finish = dict(idx0=0, idx1=1, fraction=.75, time=None)
        interval = timer.shape_interval(points, [0., 20., 40.], 0, 3, start, finish)
        self.assertEqual(interval.finish_m - interval.start_m, 10.)
        self.assertEqual((interval.start, interval.end), (0, 2))
        self.assertIsNone(interval.finish_time)
        self.assertIsNone(timer.shape_interval(points, [0., 20., 40.], 0, 3, finish, start))

    def test_grid_measures_to_last_included_sample(self):
        from test_shape_performance import timer

        points = [{'lat': 0., 'lon': x / 111320} for x in range(0, 161, 40)]
        result = timer.refine_boundaries_iteratively(points, 0, 2, (0., 0.), (0., 0.),
                                                    80., [0., 40., 80., 120., 160.], 0., 120., 0.)
        self.assertEqual(result, (0, 3))

    def test_next_valid_candidate_same_run(self):
        import contextlib
        import io
        from unittest.mock import patch
        from test_shape_performance import timer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / 'refs'
            refs.mkdir()
            line = list(range(0, 201, 5))
            (refs / 'line.gpx').write_text(gpx([line]))
            recording = root / 'recorded.gpx'
            # The first window ends at the expected point but adds a retraced
            # excursion beyond the reference beyond the strict envelope.
            detour = line[:21] + list(range(105, 246, 5)) + list(range(240, 95, -5)) + line[21:]
            recording.write_text(gpx([[*detour, *line]]))

            def candidates(*args, ranked_runs, **kwargs):
                first = 0, len(detour), .05, 0, len(detour)
                second = len(detour), len(detour) + len(line), .1, len(detour), len(detour) + len(line)
                ranked_runs.append([first, second])
                return [first]

            argv = ['timer', '-r', str(recording), '-f', str(refs),
                    '--no-refinement', '--crossing-window-max', '0']
            with patch.object(sys, 'argv', argv), \
                    patch.object(timer, 'find_all_segment_matches', side_effect=candidates), \
                    patch.object(timer, 'output_results') as output, \
                    contextlib.redirect_stderr(io.StringIO()):
                timer.main()
            rows = output.call_args.args[0]
            self.assertEqual(len(rows), 1)
            self.assertEqual(timer.event_position(rows[0]['start_crossing']), len(detour))
            self.assertAlmostEqual(rows[0]['detected_distance'], 199.775, places=2)

    def test_adjacent_sparse_traversals_are_independent(self):
        rows = match([[-20, 120, -20, 120]], range(0, 101, 5))
        self.assertEqual(len(rows), 2)

    def test_refined_interval_survives_rejected_restoration(self):
        ref = range(0, 101, 5)
        xml = gpx([ref]).replace('lat="0"', f'lat="{3 / 111320}"', 1)
        rows = match([], ref, '--candidate-margin', '.02', '--crossing-window-max', '0',
                     '--final-xtrack-max-m', '1', recording_xml=xml)
        self.assertEqual([row[3] for row in rows], ['94.89'])

    def test_single_passage_across_one_edge(self):
        for fixes in ([-20, 120], [-20, 50, 120]):
            with self.subTest(fixes=fixes):
                rows = match([fixes], range(0, 101, 5), '--single-passage')
                self.assertEqual([row[3] for row in rows], ['99.89'])

    def test_crossing_with_one_bracket_in_endpoint_box(self):
        for outer, inner in ((13, 11.9), (13, 13), (25, 11.9), (11.9, 25)):
            with self.subTest(outer=outer, inner=inner):
                rows = match([[-outer, inner, 100 - inner, 100 + outer]], range(0, 101, 5))
                self.assertEqual([row[3] for row in rows], ['99.89'])

    def test_sparse_crossing_obeys_cap(self):
        rows = match([[-20, 20, 100, 180, 220]], range(0, 201, 5),
                     '--crossing-window-max', '0')
        self.assertEqual(rows, [])

    def test_sparse_xtrack_prefilter(self):
        xml = gpx([[-20, 20, 100, 180, 220]]).replace(
            f'lat="0" lon="{100 / 111320}"', f'lat="{4 / 111320}" lon="{100 / 111320}"')
        self.assertEqual(match([], range(0, 201, 5), '--prefilter-xtrack-max-m', '1',
                               recording_xml=xml), [])

    def test_exact_crossing_uses_its_own_clock(self):
        from test_shape_performance import timer

        pts = [dict(lat=0., lon=x / 111320, time=t) for x, t in [(-5, None), (0, 123)]]
        events = timer.find_line_crossings(pts, (0., 0.), (1., 0.), 0, 2, 0., 4.)
        self.assertEqual(events[0]['time'], 123)

    def test_sparse_reentry_is_counted_by_passage_gate(self):
        from test_shape_performance import timer

        vertices = [(0, 0), (40, 0), (0, 21), (0, -21), (100, 0), (200, 0)]
        points = [dict(lat=y / 111320, lon=x / 111320) for x, y in vertices]
        self.assertFalse(timer.enforce_single_passage(
            points, 0, len(points), (0., 0.), (0., 200 / 111320), 20., .1))

    def test_late_xtrack_rejection_tries_original_window(self):
        from unittest.mock import patch
        from test_shape_performance import timer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / 'refs'
            refs.mkdir()
            line = list(range(0, 101, 5))
            (refs / 'line.gpx').write_text(gpx([line]))
            recording = root / 'recorded.gpx'
            recording.write_text(gpx([[-5, *line]]).replace(
                f'lat="0" lon="{-5 / 111320}"', f'lat="{3 / 111320}" lon="{-5 / 111320}"'))

            def candidates(*args, ranked_runs, **kwargs):
                selected = (1, len(line) + 1, .01, 1, len(line) + 1)
                ranked_runs.append([selected])
                return [selected]

            argv = ['timer', '-r', str(recording), '-f', str(refs),
                    '--crossing-window-max', '0', '--final-xtrack-max-m', '1']
            with patch.object(sys, 'argv', argv), \
                    patch.object(timer, 'find_all_segment_matches', side_effect=candidates), \
                    patch.object(timer, 'refine_boundaries_iteratively', return_value=(0, len(line) + 1)), \
                    patch.object(timer, 'refine_endpoint_boundary', side_effect=lambda *a: a[1]), \
                    patch.object(timer, 'select_crossing_window',
                                 side_effect=lambda refined, original, evaluate, margin:
                                 (refined, evaluate(*refined), False)), \
                    patch.object(timer, 'output_results') as output:
                timer.main()
            self.assertTrue(output.called)
            self.assertEqual(len(output.call_args.args[0]), 1)

    def test_debug_pair_score_for_two_crossings_on_one_edge(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / 'refs'
            refs.mkdir()
            def oblique(xs, offset):
                xml = gpx([xs])
                for x in xs:
                    lon = x / 111320
                    lat = (0.3 * x + offset) / 111320
                    xml = xml.replace(f'lat="0" lon="{lon}"', f'lat="{lat}" lon="{lon}"')
                return xml
            (refs / 'line.gpx').write_text(oblique(range(0, 101, 5), 0))
            recording = root / 'recorded.gpx'
            recording.write_text(oblique([-15, 115], -2))
            subprocess.run([sys.executable, '-B', str(ROOT / 'gpx-segment-timer.py'),
                            '-r', str(recording), '-f', str(refs), '--export-gpx',
                            '--export-gpx-file', str(root / 'bundle.gpx')],
                           capture_output=True, check=True)
            export = next(root.glob('bundle_*'))
            debug = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/debug_match_metrics.py'),
                                    str(export)], capture_output=True, text=True, check=True)
            self.assertIn('pair_shape_dtw_avg=0.000', debug.stdout)

    def test_candidate_dump_indices_are_global(self):
        import xml.etree.ElementTree as ET

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / 'refs'
            refs.mkdir()
            line = range(0, 101, 5)
            (refs / 'line.gpx').write_text(gpx([line]))
            rec = root / 'recorded.gpx'
            rec.write_text(gpx([[-1200, -1100], line]))
            cmd = [sys.executable, '-B', str(ROOT / 'gpx-segment-timer.py'),
                   '-r', str(rec), '-f', str(refs),
                   '--dump-candidates-gpx', str(root / '{ref}_{rs}_{re}.gpx')]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            export = next(root.glob('line.gpx.part2_2_*.gpx'))
            names = [name.text for name in ET.parse(export).findall('.//{*}trk/{*}name')]
            self.assertTrue(any('_s2_e22' in item for item in names))

    def test_duplicate_reference_endpoints_use_first_real_edge(self):
        from test_shape_performance import timer

        pts = [dict(lat=y / 111320, lon=0.) for y in (0, 0, 100, 100)]
        self.assertEqual(timer.shape_endpoint_normal(pts, False)[0], (0., 1.))
        self.assertEqual(timer.shape_endpoint_normal(pts, True)[0], (0., -1.))
