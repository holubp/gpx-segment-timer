"""Ordered reference-to-recording coverage in projected meters."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CoverageReport:
    fits: bool
    required_radius_m: float | None
    first_failed_m: float | None
    longest_failed_m: float
    failed_start_m: float | None
    failed_end_m: float | None


def ordered_coverage(stations, recorded_xy, radius_m):
    """Measure the corridor needed to visit each reference station in order."""
    if len(stations) < 2 or len(recorded_xy) < 2 or stations[-1][0] <= stations[0][0]:
        return CoverageReport(False, None, None, 0., None, None)

    edges = []
    for (x, y), (end_x, end_y) in zip(recorded_xy, recorded_xy[1:]):
        dx, dy = end_x - x, end_y - y
        edges.append((x, y, dx, dy, dx * dx + dy * dy))

    def visit(x, y, cursor, radius_squared):
        edge, fraction = cursor
        while edge < len(edges):
            ax, ay, dx, dy, squared_length = edges[edge]
            rx, ry = x - ax, y - ay
            if squared_length == 0:
                if rx * rx + ry * ry <= radius_squared:
                    return edge, fraction
            else:
                center = (rx * dx + ry * dy) / squared_length
                perpendicular_squared = (rx * dy - ry * dx) ** 2 / squared_length
                if perpendicular_squared <= radius_squared:
                    half = math.sqrt((radius_squared - perpendicular_squared) / squared_length)
                    left = max(fraction, center - half)
                    if left <= min(1., center + half):
                        return edge, left
            edge += 1
            fraction = 0.
        return None

    def misses(radius, stop_at_first=False):
        cursor = 0, 0.
        squared = radius * radius
        for index, (_, (x, y)) in enumerate(stations):
            reached = visit(x, y, cursor, squared)
            if reached is None:
                yield index
                if stop_at_first:
                    return
            else:
                cursor = reached

    def fits(radius):
        return next(misses(radius, True), None) is None

    failed = list(misses(radius_m))
    required = 0.
    if not fits(0.):
        x0, y0 = recorded_xy[0]
        lo = 0.
        hi = max(math.hypot(x - x0, y - y0) for _, (x, y) in stations)
        hi = max(.01, math.nextafter(hi, math.inf))
        while not fits(hi):
            hi *= 2.
        while hi - lo > .01:
            mid = (lo + hi) / 2.
            if fits(mid):
                hi = mid
            else:
                lo = mid
        required = hi
    if not failed:
        return CoverageReport(True, required, None, 0., None, None)

    positions = [position for position, _ in stations]
    limits = [positions[0], *((a + b) / 2 for a, b in zip(positions, positions[1:])),
              positions[-1]]
    best_length, best_start, best_end = 0., None, None
    first = previous = failed[0]
    for index in [*failed[1:], len(stations) + 1]:
        if index != previous + 1:
            length = limits[previous + 1] - limits[first]
            if length > best_length:
                best_length, best_start, best_end = length, limits[first], limits[previous + 1]
            first = index
        previous = index
    return CoverageReport(False, required, positions[failed[0]], best_length, best_start, best_end)
