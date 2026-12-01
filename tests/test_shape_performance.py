import importlib.util
import random
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('timer', ROOT / 'gpx-segment-timer.py')
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class ShapePerformanceTests(unittest.TestCase):
    def test_index_equals_scan(self):
        from shape_spatial import PolylineIndex

        vertices = [(0., 0.), (100., 100.), (100., 0.), (0., 100.)] * 8
        rng = random.Random(731)
        queries = [(0., 0.), (110., 0.), (50., 50.)]
        queries += [(rng.uniform(-20, 120), rng.uniform(-20, 120)) for _ in range(300)]
        for polyline in ([], vertices[:1], vertices[:2], vertices + [vertices[-1]]):
            index = PolylineIndex(polyline)
            for x, y in queries:
                self.assertEqual(index.distance(x, y), timer.point_to_polyline_distance_xy(x, y, polyline))

    def test_one_parse_for_recording_with_statistics(self):
        from unittest.mock import patch

        with patch.object(timer.gpxpy, 'parse', wraps=timer.gpxpy.parse) as parse:
            points = timer.load_gpx_points(str(ROOT / 'example.gpx'), stats_label='Recorded')
        self.assertEqual(len(points), 10115)
        self.assertEqual(parse.call_count, 1)

    def test_alignment_is_not_repeated_before_grid(self):
        from unittest.mock import patch
        import sys

        argv = ['timer', '-r', str(ROOT / 'tests/data/synthetic/match_noise/recorded.gpx'),
                '-f', str(ROOT / 'segments')]
        with patch.object(sys, 'argv', argv), \
                patch.object(timer, 'output_results'), \
                patch.object(timer, 'build_centered_xy', wraps=timer.build_centered_xy) as centered:
            timer.main()
        self.assertEqual(centered.call_count, 0)

    def test_one_index_per_reference_in_multipart_recording(self):
        import sys
        import tempfile
        from unittest.mock import patch
        from test_shape_boundaries import gpx

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = root / 'refs'
            refs.mkdir()
            line = range(0, 101, 5)
            (refs / 'line.gpx').write_text(gpx([line]))
            recorded = root / 'recorded.gpx'
            recorded.write_text(gpx([line, line]))
            argv = ['timer', '-r', str(recorded), '-f', str(refs),
                    '--final-xtrack-max-m', '1']
            with patch.object(sys, 'argv', argv), \
                    patch.object(timer, 'PolylineIndex', wraps=timer.PolylineIndex) as index, \
                    patch.object(timer, 'output_results') as output:
                timer.main()
            self.assertEqual(len(output.call_args.args[0]), 2)
            self.assertEqual(index.call_count, 1)
