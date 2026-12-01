"""Evaluate trial recovery rules on independently labeled, generated traversals."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('timer', ROOT / 'gpx-segment-timer.py')
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


def to_points(vertices):
    return [dict(lat=y / 111320, lon=x / 111320) for x, y in vertices]


def generated_cases():
    line = [(x, 0.) for x in range(0, 201, 5)]
    retry = line[:21] + line[12:20][::-1] + line[13:]
    detour = line[:21] + [(100., 40.), (100., 0.)] + line[21:]
    square = [(0., 0.), (100., 0.), (100., 100.), (0., 100.), (0., 0.)]
    double = square + square[1:]
    triple = double + square[1:]
    yield 'retry-40m', line, retry, True
    yield 'lateral-detour', line, detour, False
    yield 'stop', line, line[:21] + [line[20]] * 10 + line[21:], True
    yield 'one-lap', square, square, True
    yield 'extra-lap', square, double, False
    yield 'two-lap-reference', double, double, True
    yield 'three-vs-two', double, triple, False


def directed_departures(path, anchor, direction, radius):
    """Count forward departures through the start line within its corridor."""
    length = math.hypot(*direction)
    x, y = (d / length for d in direction)
    projected = [(x * (a - anchor[0]) + y * (b - anchor[1]),
                  -y * (a - anchor[0]) + x * (b - anchor[1])) for a, b in path]
    count = 0
    for (a, cross_a), (b, cross_b) in zip(projected, projected[1:]):
        if a <= 0 < b:
            fraction = -a / (b - a)
            if abs(cross_a + fraction * (cross_b - cross_a)) <= radius:
                count += 1
    return count


def evaluate(reference, recording, radius):
    ref = to_points(reference)
    rec = to_points(recording)
    ref_distance = timer.compute_total_distance(ref)
    distance = timer.compute_total_distance(rec)
    ratio = distance / ref_distance
    origin = ref[0]['lat'], ref[0]['lon']
    lat = sum(point['lat'] for point in ref) / len(ref)
    stations = timer.coverage_stations(ref, lat, origin)
    rec_xy = timer._points_to_xy([(p['lat'], p['lon']) for p in rec], origin, lat)
    report = timer.ordered_coverage(stations, rec_xy, radius)
    corridor = timer.PolylineIndex(timer._points_to_xy(
        [(p['lat'], p['lon']) for p in ref], origin, lat))
    outside = max(corridor.distance(*point) for point in rec_xy)
    samples = timer.compute_resample_count(ref, 8, 400)
    ref_shape = timer.build_shape_sequence(timer.resample_points(ref, samples), 'step_vectors', lat)
    avg, local = timer.score_shape_window(rec, ref_shape, ref_distance, samples, 'step_vectors',
                                          lat, timer._DTW_DISTANCE_FN, 30.)
    vector = tuple(b - a for a, b in zip(reference[0], reference[1]))
    repeats = directed_departures(recording, reference[0], vector, radius)
    expected_repeats = directed_departures(reference, reference[0], vector, radius)
    ordinary = .8 <= ratio <= 1.2 and avg < 50. and local <= 5. and outside <= radius
    return dict(distance_m=distance, length_ratio=ratio, dtw_avg=avg, dtw_local=local,
                baseline_eligible=ordinary, coverage_eligible=ordinary and report.fits,
                retry_eligible=ratio >= .8 and report.fits and outside <= radius
                and repeats == expected_repeats, ordered_radius_m=report.required_radius_m,
                max_recorded_deviation_m=outside, starts=repeats, reference_starts=expected_repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated', action='store_true', required=True)
    args = parser.parse_args()
    for name, reference, recording, expected in generated_cases():
        print(json.dumps(dict(case=name, expected=expected, **evaluate(reference, recording, 10.))))


if __name__ == '__main__':
    main()
