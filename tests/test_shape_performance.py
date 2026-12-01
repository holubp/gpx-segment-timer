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
