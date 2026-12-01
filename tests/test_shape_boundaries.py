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


def match(parts, reference=range(0, 201, 5), *options):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        refs = root / 'refs'
        refs.mkdir()
        (refs / 'straight.gpx').write_text(gpx([reference]))
        recorded = root / 'recorded.gpx'
        recorded.write_text(gpx(parts))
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
