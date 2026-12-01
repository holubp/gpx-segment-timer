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


def resample_timed_path(recording, rate):
    """Sample each one-second edge with uniform or alternating intervals."""
    intervals = ((0., .1, .7) if rate == "uneven"
                 else [index / int(rate) for index in range(int(rate))])
    return [(x + fraction * (next_x - x), y + fraction * (next_y - y))
            for (x, y), (next_x, next_y) in zip(recording, recording[1:])
            for fraction in intervals] + [recording[-1]]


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


def evaluate_pairs(reference, recording, radius):
    """Enumerate observed boundary pairs for each short generated recording."""
    points = to_points(recording)
    ref = to_points(reference)
    cumulative = [0.]
    for a, b in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + timer.haversine_distance(
            (a["lat"], a["lon"]), (b["lat"], b["lon"])))

    def events(end):
        anchor_point = ref[-1 if end else 0]
        neighbor = ref[-2 if end else 1]
        anchor = anchor_point["lat"], anchor_point["lon"]
        normal, latitude = timer.compute_line_normal(anchor, (neighbor["lat"], neighbor["lon"]))
        found = timer.find_line_crossings(points, anchor, normal, 0, len(points), latitude, radius)
        if end:
            normal = -normal[0], -normal[1]
        return timer.prefer_forward_crossings(points, found, anchor, normal, latitude, require_forward=True)

    rows = []
    finish_events = events(True)
    for start in events(False):
        for finish in finish_events:
            interval = timer.shape_interval(points, cumulative, 0, len(points), start, finish)
            if interval is None:
                continue
            clipped = timer.shape_interval_points(points, interval)
            vertices = [(point["lon"] * 111320, point["lat"] * 111320) for point in clipped]
            rows.append(dict(start_position=interval.start_position, finish_position=interval.finish_position,
                             **evaluate(reference, vertices, radius)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated', action='store_true', required=True)
    args = parser.parse_args()
    for name, reference, recording, expected in generated_cases():
        for rate in ('1', '5', '10', '20', 'uneven'):
            samples = resample_timed_path(recording, rate)
            result = evaluate(reference, samples, 10.)
            pairs = evaluate_pairs(reference, samples, 10.)
            print(json.dumps(dict(case=name, rate=rate, duration_s=len(recording) - 1,
                                  expected=expected, candidate_pairs=len(pairs),
                                  eligible_pairs=sum(pair["retry_eligible"] for pair in pairs), **result)))


if __name__ == '__main__':
    main()
