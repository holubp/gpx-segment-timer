#!/usr/bin/env python3
"""
GPX Segment Time Measurement Script

This script compares a recorded GPX track against reference segments (GPX files)
to measure elapsed time on each segment. It is designed to be robust against varying
sampling frequencies, nonuniform point counts, and repeated segments (e.g., laps).

The matching process is performed in several stages:
  1. A coarse candidate window is identified based on cumulative distances.
  2. A DTW-based refinement (using uniformly resampled points) produces a preliminary candidate.
  3. An iterative grid search (with independent windows for start and end) adjusts the candidate
     boundaries so that the overall candidate segment length approximates that of the reference.
  4. A final local sliding-window refinement ("endpoint anchoring") adjusts each endpoint independently.
     For each endpoint, a short subsegment (length L, default 10% of resample_count, min 3) is compared
     against the corresponding reference subsegment, and the candidate boundary is slid within a local window.
     
By default, if the candidate’s start or end deviates beyond the specified --bbox-margin from the reference,
the segment is rejected. Use --skip-endpoint-checks to allow segments with boundary deviations
(only a warning is logged).

Detected segments (with boundary, DTW, and timing information) are output and optionally exported as GPX.

Output can be printed as a pretty table (stdout), CSV, or XLSX.

Author: Petr Holub
Date: 2025
"""

import os
import math
import argparse
import datetime
import csv
import logging
from functools import cache
import sys
import bisect
from collections import namedtuple
from typing import List, Tuple, Dict, Optional, Any
import re

import gpxpy
from fastdtw import fastdtw
from shape_spatial import PolylineIndex
from shape_coverage import ordered_coverage

OVERALL_BBOX_FACTOR = 3.33

def read_gpx(filepath: str, stats_label: Optional[str] = None) -> gpxpy.gpx.GPX:
    """Parse a GPX input once and report track statistics when requested."""
    try:
        with open(filepath, "r", encoding="utf-8") as handle:
            gpx = gpxpy.parse(handle)
    except Exception as exc:
        if stats_label is not None:
            logging.warning("Failed to parse %s for stats: %s", filepath, exc)
        raise
    if stats_label is not None and logging.getLogger().isEnabledFor(logging.INFO):
        details = []
        total_points = 0
        for index, track in enumerate(gpx.tracks, 1):
            count = sum(len(segment.points) for segment in track.segments)
            total_points += count
            details.append(f"track{index}={count} pts in {len(track.segments)} segs")
        logging.info("%s GPX stats: %d track(s), %d total points (%s)",
                     stats_label, len(gpx.tracks), total_points, "; ".join(details))
    return gpx


def export_candidate_runs_to_gpx(recorded_points: List[Dict[str, Any]],
                                 runs_and_candidates: List[Tuple[int, Tuple[int,int], List[Tuple[int,int]]]],
                                 ref_name: str,
                                 pattern: str, index_offset: int = 0) -> None:
    import gpxpy.gpx
    safe_ref = re.sub(r'[^A-Za-z0-9_.-]+', '_', ref_name)
    for run_idx, (rs, re_), cands in runs_and_candidates:
        if not cands:
            continue
        gpx = gpxpy.gpx.GPX()
        for (s, e) in cands:
            trk = gpxpy.gpx.GPXTrack(name=f"{safe_ref}_s{s+index_offset}_e{e+index_offset}")
            gpx.tracks.append(trk)
            seg = gpxpy.gpx.GPXTrackSegment()
            trk.segments.append(seg)
            for i in range(s, e+1):
                pt = recorded_points[i]
                seg.points.append(gpxpy.gpx.GPXTrackPoint(pt['lat'], pt['lon'], time=pt.get('time')))
        out_path = pattern.format(ref=safe_ref, run=run_idx, rs=rs+index_offset, re=re_+index_offset, n=len(cands))
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(gpx.to_xml())
        logging.info("Dumped %d candidate segments to GPX: %s", len(cands), out_path)

# Try to import openpyxl for XLSX output.
try:
    from openpyxl import Workbook
except ImportError:
    Workbook = None

# -------------------------------------
# Helper Functions
# -------------------------------------


def enforce_single_passage(recorded_points, start_idx, end_idx, ref_start_coords, ref_end_coords, radius_m, edge_frac):
    """Require one continuous visit to each endpoint buffer in the expected order."""
    points = recorded_points[start_idx:end_idx]
    if len(points) < 2:
        return False
    starts = _circle_visits(points, ref_start_coords, radius_m, include_touches=True)
    finishes = _circle_visits(points, ref_end_coords, radius_m, include_touches=True)
    if len(starts) != 1 or len(finishes) != 1:
        return False
    first, leave = starts[0]
    arrive, last = finishes[0]
    cumulative = [0.]
    for a, b in zip(points, points[1:]):
        cumulative.append(cumulative[-1] + haversine_distance(
            (a["lat"], a["lon"]), (b["lat"], b["lon"])))

    def distance_at(position):
        left = min(int(position), len(points) - 2)
        return cumulative[left] + (position - left) * (cumulative[left + 1] - cumulative[left])

    length = cumulative[-1]
    edge_m = edge_frac * length
    return (distance_at(first) <= edge_m and length - distance_at(last) <= edge_m
            and distance_at(leave) < length / 2 <= distance_at(arrive) and leave < arrive)


def single_passage_eligible(ref_points, radius_m, edge_frac):
    """Check that the reference itself supports the optional passage rule."""
    start = ref_points[0]["lat"], ref_points[0]["lon"]
    finish = ref_points[-1]["lat"], ref_points[-1]["lon"]
    if haversine_distance(start, finish) <= 2 * radius_m:
        return False
    if not enforce_single_passage(ref_points, 0, len(ref_points), start, finish, radius_m, edge_frac):
        return False

    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    vertices = [start]
    for point in ref_points[1:]:
        coordinate = point["lat"], point["lon"]
        if coordinate != vertices[-1]:
            vertices.append(coordinate)
    edges = list(zip(vertices, vertices[1:]))
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 2:]:
            if any(max(min(a[k], b[k]), min(c[k], d[k])) >
                   min(max(a[k], b[k]), max(c[k], d[k])) for k in (0, 1)):
                continue
            if turn(a, b, c) * turn(a, b, d) <= 0 and turn(c, d, a) * turn(c, d, b) <= 0:
                return False
    return True


def haversine_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Compute the haversine distance (in meters) between two (lat, lon) points."""
    radius = 6371000  # Earth's radius in meters
    lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
    lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return radius * c

def load_gpx_points(filepath: str, stats_label: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read GPX track points in original order."""
    points = _flatten_track_points_from_gpx(read_gpx(filepath, stats_label))
    logging.debug("Loaded %d points from %s.", len(points), filepath)
    return points


def _normalize_marker_name(name: Optional[str]) -> str:
    if not name:
        return ""
    return name.strip().lower()


def _extract_marker_label(obj: Any) -> str:
    """
    Extract marker label from GPX entities using common fields.
    Priority: name -> description/desc -> comment/cmt.
    """
    raw = getattr(obj, "name", None)
    if not raw:
        raw = getattr(obj, "description", None)
    if not raw:
        raw = getattr(obj, "desc", None)
    if not raw:
        raw = getattr(obj, "comment", None)
    if not raw:
        raw = getattr(obj, "cmt", None)
    return _normalize_marker_name(raw)


def _point_record(lat: float, lon: float, time_val: Any = None) -> Dict[str, Any]:
    return {"lat": lat, "lon": lon, "time": time_val}


def _flatten_track_points_from_gpx(gpx: Any) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []
    for track in gpx.tracks:
        for segment in track.segments:
            for point in segment.points:
                points.append(_point_record(point.latitude, point.longitude, point.time))
    return points


def recorded_parts(gpx):
    """Return original track segment ranges in flattened sample coordinates."""
    parts = []
    cursor = 0
    for track in gpx.tracks:
        for segment in track.segments:
            if segment.points:
                end = cursor + len(segment.points)
                parts.append((cursor, end))
                cursor = end
    return parts


def _extract_named_marker_points(gpx: Any) -> Tuple[List[Tuple[str, Dict[str, Any], int]], List[str]]:
    markers: List[Tuple[str, Dict[str, Any], int]] = []
    warnings: List[str] = []
    order = 0

    for wp in gpx.waypoints:
        mname = _extract_marker_label(wp)
        if mname in ("start", "finish") or mname.startswith("trap"):
            markers.append((mname, _point_record(wp.latitude, wp.longitude, wp.time), order))
        elif mname:
            warnings.append(f"ignored named point '{mname}' (not start/finish/trap*)")
        order += 1

    for route in gpx.routes:
        for pt in route.points:
            mname = _extract_marker_label(pt)
            if mname in ("start", "finish") or mname.startswith("trap"):
                markers.append((mname, _point_record(pt.latitude, pt.longitude, getattr(pt, "time", None)), order))
            elif mname:
                warnings.append(f"ignored named point '{mname}' (not start/finish/trap*)")
            order += 1

    for track in gpx.tracks:
        for seg in track.segments:
            for pt in seg.points:
                mname = _extract_marker_label(pt)
                if mname in ("start", "finish") or mname.startswith("trap"):
                    markers.append((mname, _point_record(pt.latitude, pt.longitude, getattr(pt, "time", None)), order))
                elif mname:
                    warnings.append(f"ignored named point '{mname}' (not start/finish/trap*)")
                order += 1
    return markers, warnings


def _extract_named_lines(gpx: Any) -> Tuple[Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]], List[str]]:
    lines: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    warnings: List[str] = []

    def extract_points(container: Any) -> List[Dict[str, Any]]:
        pts: List[Dict[str, Any]] = []
        if hasattr(container, "segments"):
            for seg in container.segments:
                for pt in seg.points:
                    pts.append(_point_record(pt.latitude, pt.longitude, getattr(pt, "time", None)))
        elif hasattr(container, "points"):
            for pt in container.points:
                pts.append(_point_record(pt.latitude, pt.longitude, getattr(pt, "time", None)))
        return pts

    for track in gpx.tracks:
        name = _extract_marker_label(track)
        pts = extract_points(track)
        if name in ("start", "finish"):
            if len(pts) == 2:
                if name in lines:
                    warnings.append(f"duplicate named line '{name}' found; using first definition")
                else:
                    lines[name] = (pts[0], pts[1])
            else:
                warnings.append(f"named line '{name}' must contain exactly 2 points, got {len(pts)}")
        elif name:
            warnings.append(f"ignored named line '{name}' (not start/finish, points={len(pts)})")

    for route in gpx.routes:
        name = _extract_marker_label(route)
        pts = extract_points(route)
        if name in ("start", "finish"):
            if len(pts) == 2:
                if name in lines:
                    warnings.append(f"duplicate named line '{name}' found; using first definition")
                else:
                    lines[name] = (pts[0], pts[1])
            else:
                warnings.append(f"named line '{name}' must contain exactly 2 points, got {len(pts)}")
        elif name:
            warnings.append(f"ignored named line '{name}' (not start/finish, points={len(pts)})")
    return lines, warnings


def _resolve_marker_radius(base_radius_m: float, specific_radius_m: float) -> float:
    radius = specific_radius_m if specific_radius_m >= 0 else base_radius_m
    return max(0.1, float(radius))


def _window_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def load_reference_definitions(folder: str) -> Dict[str, Dict[str, Any]]:
    """Load all GPX references with auto-detected shape/point/line/hybrid modes."""
    segments: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(folder):
        raise ValueError(f"Reference folder '{folder}' is not a valid directory.")
    for filename in os.listdir(folder):
        if filename.lower().endswith('.gpx'):
            filepath = os.path.join(folder, filename)
            gpx = read_gpx(filepath, f"Reference {filename}")
            shape_points = _flatten_track_points_from_gpx(gpx)
            named_markers, marker_warnings = _extract_named_marker_points(gpx)
            named_lines, line_warnings = _extract_named_lines(gpx)

            start_points = [(pt, order) for (name, pt, order) in named_markers if name == "start"]
            finish_points = [(pt, order) for (name, pt, order) in named_markers if name == "finish"]
            trap_points = [(name, pt, order) for (name, pt, order) in named_markers if name.startswith("trap")]
            trap_points.sort(key=lambda x: x[2])

            warnings = marker_warnings + line_warnings
            start_point = start_points[0][0] if start_points else None
            finish_point = finish_points[0][0] if finish_points else None
            if len(start_points) > 1:
                warnings.append(f"multiple 'start' points found ({len(start_points)}); using first")
            if len(finish_points) > 1:
                warnings.append(f"multiple 'finish' points found ({len(finish_points)}); using first")

            has_marker_hint = bool(start_points or finish_points or "start" in named_lines or "finish" in named_lines)
            has_points = start_point is not None and finish_point is not None
            has_lines = "start" in named_lines and "finish" in named_lines

            if has_marker_hint:
                if has_points and has_lines:
                    mode = "hybrid"
                elif has_points:
                    mode = "point"
                elif has_lines:
                    mode = "line"
                else:
                    mode = "marker_invalid"
            else:
                mode = "shape"

            ref_def = {
                "filename": filename,
                "filepath": filepath,
                "mode": mode,
                "shape_points": shape_points,
                "start_point": start_point,
                "finish_point": finish_point,
                "trap_points": trap_points,
                "start_line": named_lines.get("start"),
                "finish_line": named_lines.get("finish"),
                "warnings": warnings,
            }
            if mode == "shape" and not shape_points:
                continue
            if mode != "shape" and mode != "marker_invalid" and not shape_points:
                # Keep marker-only references valid even if they do not include a shape track.
                ref_def["shape_points"] = []
            segments[filename] = ref_def
            logging.debug(
                "Loaded reference '%s' mode=%s shape_points=%d traps=%d",
                filename, mode, len(ref_def["shape_points"]), len(trap_points)
            )
    return segments

def compute_total_distance(points: List[Dict[str, Any]]) -> float:
    """Compute the total distance (in meters) of a track by summing successive point distances."""
    assert len(points) >= 1, "At least one point required."
    total = 0.0
    for i in range(1, len(points)):
        total += haversine_distance((points[i-1]['lat'], points[i-1]['lon']),
                                    (points[i]['lat'], points[i]['lon']))
    logging.debug("Computed total distance: %.2f m for %d points.", total, len(points))
    return total

def resample_points(points: List[Dict[str, Any]], num_samples: int) -> List[Tuple[float, float]]:
    """
    Uniformly resample points along the cumulative distance.
    Returns a list of (lat, lon) tuples.
    """
    if not points:
        return []
    if len(points) < 2:
        return [(points[0]['lat'], points[0]['lon'])]
    cum_dists = [0.0]
    for i in range(1, len(points)):
        d = haversine_distance((points[i-1]['lat'], points[i-1]['lon']),
                               (points[i]['lat'], points[i]['lon']))
        cum_dists.append(cum_dists[-1] + d)
    total_dist = cum_dists[-1]
    targets = [i * total_dist / (num_samples - 1) for i in range(num_samples)]
    new_pts: List[Tuple[float, float]] = []
    j = 0
    for t in targets:
        while j < len(cum_dists) - 1 and cum_dists[j+1] < t:
            j += 1
        if j >= len(points) - 1:
            new_pts.append((points[-1]['lat'], points[-1]['lon']))
        else:
            seg_len = cum_dists[j+1] - cum_dists[j]
            if seg_len == 0:
                new_pts.append((points[j]['lat'], points[j]['lon']))
            else:
                r = (t - cum_dists[j]) / seg_len
                lat = points[j]['lat'] + r * (points[j+1]['lat'] - points[j]['lat'])
                lon = points[j]['lon'] + r * (points[j+1]['lon'] - points[j]['lon'])
                new_pts.append((lat, lon))
    #logging.debug("Resampled from %d to %d points.", len(points), num_samples)
    return new_pts

def sample_distance_interval(points: List[Dict[str, Any]], cumulative: List[float],
                             start_m: float, end_m: float, count: int) -> Tuple[Tuple[Tuple[float, float], ...], Tuple[float, ...]]:
    """Sample a physical comparison interval and map it to original sample indices.

    Returns immutable latitude/longitude samples and fractional original indices.
    Only the comparison copy is resampled. Interpolating across an original edge
    does not assert that additional measurements exist within a recording gap.
    """
    if not points or len(cumulative) != len(points):
        raise ValueError('Distance sampling requires one cumulative distance per point.')
    if count < 2 or not math.isfinite(start_m) or not math.isfinite(end_m):
        raise ValueError('Distance sampling requires finite bounds and at least two samples.')
    if start_m < cumulative[0] - 1e-6 or end_m > cumulative[-1] + 1e-6 or end_m < start_m:
        raise ValueError('Comparison interval is outside the recorded polyline.')
    samples, positions = [], []
    for k in range(count):
        target = max(cumulative[0], min(cumulative[-1], start_m + (end_m - start_m) * k / (count - 1)))
        left = min(len(points) - 1, max(0, bisect.bisect_right(cumulative, target) - 1))
        if left == len(points) - 1:
            samples.append((points[left]['lat'], points[left]['lon']))
            positions.append(float(left))
            continue
        length = cumulative[left + 1] - cumulative[left]
        fraction = 0.0 if length <= 0 else (target - cumulative[left]) / length
        a, b = points[left], points[left + 1]
        samples.append((a['lat'] + fraction * (b['lat'] - a['lat']),
                        a['lon'] + fraction * (b['lon'] - a['lon'])))
        positions.append(left + fraction)
    return tuple(samples), tuple(positions)


def make_distance_sampler(points: List[Dict[str, Any]], cumulative: List[float],
                           max_entries: int = 256) -> Any:
    """Create a bounded comparison cache scoped to one immutable source polyline.

    Keys include exact distance bounds and comparison count. Each result retains
    its original-index mapping. FIFO eviction bounds memory independently of
    recording length; independent references own separate caches.
    """
    if max_entries < 1:
        raise ValueError('Comparison cache must hold at least one interval.')
    distances = cumulative[:len(points)]
    cache: Dict[Tuple[float, float, int], Any] = {}

    def sample(start_m: float, end_m: float, count: int) -> Any:
        key = (start_m, end_m, count)
        if key not in cache:
            result = sample_distance_interval(points, distances, start_m, end_m, count)
            if len(cache) >= max_entries:
                del cache[next(iter(cache))]
            cache[key] = result
        return cache[key]

    return sample


def compute_resample_count(points: List[Dict[str, Any]],
                           target_spacing_m: float,
                           max_points: int) -> int:
    if target_spacing_m <= 0:
        return max(2, min(max_points, len(points)))
    total_distance = compute_total_distance(points)
    count = max(2, int(total_distance / target_spacing_m) + 1)
    return max(2, min(max_points, count))

def _vector_distance(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))

_DTW_DISTANCE_FN = _vector_distance

def make_dtw_distance(penalty: str,
                      scale_m: float,
                      huber_k: float) -> Any:
    def dist(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
        d = _vector_distance(a, b)
        if penalty == "quadratic":
            if scale_m <= 0:
                return d * d
            return (d * d) / scale_m
        if penalty == "huber":
            if huber_k <= 0:
                return d
            if d <= huber_k:
                return d
            return huber_k + ((d - huber_k) ** 2) / (2.0 * huber_k)
        return d
    return dist

def _point_to_xy(lat: float, lon: float, origin: Tuple[float, float], lat_scale_ref: float) -> Tuple[float, float]:
    meters_per_deg = 111320.0
    dlat = lat - origin[0]
    dlon = lon - origin[1]
    x = dlon * math.cos(math.radians(lat_scale_ref)) * meters_per_deg
    y = dlat * meters_per_deg
    return (x, y)

def offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
    meters_per_deg = 111320.0
    dlat = north_m / meters_per_deg
    dlon = east_m / (meters_per_deg * math.cos(math.radians(lat))) if meters_per_deg != 0 else 0.0
    return (lat + dlat, lon + dlon)

def _points_to_xy(points: List[Tuple[float, float]],
                  origin: Tuple[float, float],
                  lat_scale_ref: float) -> List[Tuple[float, float]]:
    return [_point_to_xy(lat, lon, origin, lat_scale_ref) for lat, lon in points]

def point_to_polyline_distance_xy(px: float, py: float, poly_xy: List[Tuple[float, float]]) -> float:
    if len(poly_xy) < 2:
        return float("inf")
    best = float("inf")
    for i in range(len(poly_xy) - 1):
        x1, y1 = poly_xy[i]
        x2, y2 = poly_xy[i + 1]
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            dist = math.hypot(px - x1, py - y1)
        else:
            t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
            t = max(0.0, min(1.0, t))
            proj_x = x1 + t * dx
            proj_y = y1 + t * dy
            dist = math.hypot(px - proj_x, py - proj_y)
        if dist < best:
            best = dist
    return best

def compute_xtrack_stats(points: List[Dict[str, Any]],
                         ref_points: List[Dict[str, Any]],
                         lat_scale_ref: float,
                         start_idx: int,
                         end_idx: int,
                         sample_max: int = 0, *, ref_index=None) -> Tuple[Optional[float], Optional[float]]:
    if end_idx - start_idx < 2:
        return None, None
    ref_origin = (ref_points[0]["lat"], ref_points[0]["lon"])
    ref_poly_xy = _points_to_xy([(p["lat"], p["lon"]) for p in ref_points], ref_origin, lat_scale_ref)
    if not ref_poly_xy:
        return None, None
    index = ref_index or PolylineIndex(ref_poly_xy)
    total_len = end_idx - start_idx
    step = 1
    if sample_max > 0 and total_len > sample_max:
        step = max(1, total_len // sample_max)
    dists: List[float] = []
    for i in range(start_idx, end_idx, step):
        pt = points[i]
        px, py = _point_to_xy(pt["lat"], pt["lon"], ref_origin, lat_scale_ref)
        dists.append(index.distance(px, py))
    if not dists:
        return None, None
    dists.sort()
    p95_idx = int(math.ceil(0.95 * len(dists))) - 1
    p95 = dists[max(0, min(p95_idx, len(dists) - 1))]
    return p95, dists[-1]

def build_shape_sequence(points_latlon: List[Tuple[float, float]],
                         shape_mode: str,
                         lat_scale_ref: float) -> List[Tuple[float, ...]]:
    if not points_latlon:
        return []
    if shape_mode == "step_vectors":
        xy = _points_to_xy(points_latlon, points_latlon[0], lat_scale_ref)
        return [(xy[i][0] - xy[i-1][0], xy[i][1] - xy[i-1][1]) for i in range(1, len(xy))]
    if shape_mode == "heading":
        xy = _points_to_xy(points_latlon, points_latlon[0], lat_scale_ref)
        seq = []
        for i in range(1, len(xy)):
            dx = xy[i][0] - xy[i-1][0]
            dy = xy[i][1] - xy[i-1][1]
            length = math.hypot(dx, dy)
            if length == 0:
                seq.append((1.0, 0.0, 0.0))
            else:
                seq.append((dx / length, dy / length, length))
        return seq
    if shape_mode == "centered":
        xy = _points_to_xy(points_latlon, points_latlon[0], lat_scale_ref)
        cx = sum(p[0] for p in xy) / len(xy)
        cy = sum(p[1] for p in xy) / len(xy)
        return [(p[0] - cx, p[1] - cy) for p in xy]
    return build_shape_sequence(points_latlon, "step_vectors", lat_scale_ref)

def build_centered_xy(points_latlon: List[Tuple[float, float]],
                      lat_scale_ref: float) -> List[Tuple[float, float]]:
    if not points_latlon:
        return []
    xy = _points_to_xy(points_latlon, points_latlon[0], lat_scale_ref)
    cx = sum(p[0] for p in xy) / len(xy)
    cy = sum(p[1] for p in xy) / len(xy)
    return [(p[0] - cx, p[1] - cy) for p in xy]

def compute_line_normal(p0: Tuple[float, float],
                        p1: Tuple[float, float]) -> Tuple[Tuple[float, float], float]:
    lat_scale_ref = p0[0]
    v = _point_to_xy(p1[0], p1[1], p0, lat_scale_ref)
    nx, ny = v[0], v[1]
    norm = math.hypot(nx, ny)
    if norm == 0:
        return (1.0, 0.0), lat_scale_ref
    return (nx / norm, ny / norm), lat_scale_ref

def shape_endpoint_normal(ref_points, at_finish):
    """Orient the boundary from an endpoint toward its first distinct neighbor."""
    points = reversed(ref_points) if at_finish else iter(ref_points)
    endpoint = next(points)
    anchor = endpoint["lat"], endpoint["lon"]
    for point in points:
        coords = point["lat"], point["lon"]
        if coords != anchor:
            return compute_line_normal(anchor, coords)
    return compute_line_normal(anchor, anchor)


def compute_median_time_step(points: List[Dict[str, Any]]) -> Optional[float]:
    deltas: List[float] = []
    prev_time = None
    for pt in points:
        t = pt.get("time")
        if t is None:
            prev_time = None
            continue
        if prev_time is not None:
            delta = (t - prev_time).total_seconds()
            if delta > 0:
                deltas.append(delta)
        prev_time = t
    if not deltas:
        return None
    deltas.sort()
    mid = len(deltas) // 2
    if len(deltas) % 2 == 1:
        return deltas[mid]
    return (deltas[mid - 1] + deltas[mid]) / 2.0

def log_config(args: argparse.Namespace, label: str) -> None:
    logging.info("%s config:", label)
    for key in sorted(vars(args).keys()):
        logging.info("  %s=%s", key, getattr(args, key))


def apply_matching_preset(args: argparse.Namespace) -> None:
    """Apply preset defaults while preserving explicit command-line values."""
    presets = {
        "normal": {
            "crossing_window_max": 20.0,
            "strict_envelope_window_m": 30.0,
            "strict_envelope_off_pct": 0.2,
            "envelope_max_m": 5.0,
            "dtw_window_m": 30.0,
            "dtw_window_max_avg": 5.0,
        },
        "tight": {
            "crossing_window_max": 20.0,
            "strict_envelope_window_m": 30.0,
            "strict_envelope_off_pct": 0.2,
            "envelope_max_m": 2.0,
            "dtw_window_m": 30.0,
            "dtw_window_max_avg": 1.5,
        },
        "loose": {
            "crossing_window_max": 100.0,
            "strict_envelope_window_m": 30.0,
            "strict_envelope_off_pct": 0.2,
            "envelope_max_m": 10.0,
            "dtw_window_m": 30.0,
            "dtw_window_max_avg": 15.0,
        },
        "loosest": {
            "crossing_window_max": 200.0,
            "strict_envelope_window_m": 30.0,
            "strict_envelope_off_pct": 0.2,
            "envelope_max_m": 50.0,
            "dtw_window_m": 30.0,
            "dtw_window_max_avg": 25.0,
            "gps_error_m": 24.0,
        },
    }
    presets["standard"] = presets["normal"]
    presets["normal-widetrack"] = {**presets["normal"], "envelope_max_m": 10.0}
    # Physical defaults are calibrated independently from the historical 20 samples.
    iterative_default_m = 200.0 if args.matching_preset in ('loose', 'loosest') else 50.0
    for key in ('iterative_window_start', 'iterative_window_end'):
        if hasattr(args, key) and getattr(args, key) is None:
            setattr(args, key, iterative_default_m)
    if args.crossing_window_max is None:
        args.crossing_window_max = presets.get(args.matching_preset, {}).get('crossing_window_max', 20.0)
    if args.matching_preset == "none":
        return
    preset = presets.get(args.matching_preset)
    if not preset:
        return
    if args.strict_envelope_window_m is None:
        args.strict_envelope_window_m = preset["strict_envelope_window_m"]
    if args.strict_envelope_off_pct is None:
        args.strict_envelope_off_pct = preset["strict_envelope_off_pct"]
    if args.envelope_max_m is None:
        args.envelope_max_m = preset["envelope_max_m"]
    if args.dtw_window_m is None:
        args.dtw_window_m = preset["dtw_window_m"]
    if args.dtw_window_max_avg is None:
        args.dtw_window_max_avg = preset["dtw_window_max_avg"]
    if "gps_error_m" in preset:
        if args.gps_error_m is None or (args.matching_preset == "loosest" and args.gps_error_m == 12.0):
            args.gps_error_m = preset["gps_error_m"]

def find_line_crossing(recorded_points: List[Dict[str, Any]],
                       line_anchor: Tuple[float, float],
                       line_normal: Tuple[float, float],
                       start_idx: int,
                       end_idx: int,
                       lat_scale_ref: float,
                       pick_last: bool,
                       line_half_len: Optional[float] = None) -> Optional[Dict[str, Any]]:
    crossings = find_line_crossings(
        recorded_points, line_anchor, line_normal, start_idx, end_idx, lat_scale_ref, line_half_len
    )
    if not crossings:
        return None
    return crossings[-1] if pick_last else crossings[0]

def find_line_crossings(recorded_points: List[Dict[str, Any]],
                        line_anchor: Tuple[float, float],
                        line_normal: Tuple[float, float],
                        start_idx: int,
                        end_idx: int,
                        lat_scale_ref: float,
                        line_half_len: Optional[float] = None) -> List[Dict[str, Any]]:
    if end_idx - start_idx < 2:
        return []
    crossings: List[Dict[str, Any]] = []
    tangent = (-line_normal[1], line_normal[0])
    for i in range(start_idx, end_idx - 1):
        p0 = recorded_points[i]
        p1 = recorded_points[i + 1]
        x0, y0 = _point_to_xy(p0["lat"], p0["lon"], line_anchor, lat_scale_ref)
        x1, y1 = _point_to_xy(p1["lat"], p1["lon"], line_anchor, lat_scale_ref)
        d0 = x0 * line_normal[0] + y0 * line_normal[1]
        d1 = x1 * line_normal[0] + y1 * line_normal[1]
        t0 = x0 * tangent[0] + y0 * tangent[1]
        t1 = x1 * tangent[0] + y1 * tangent[1]
        if d0 == 0.0 and d1 == 0.0:
            continue
        if d0 == 0.0:
            # The preceding edge already emitted this exact on-line vertex.
            # Counting it twice makes event counts depend on sample placement.
            if crossings and crossings[-1]['idx1'] == i:
                continue
            if line_half_len is not None and abs(t0) > line_half_len:
                continue
            crossings.append({
                "idx0": i,
                "idx1": i,
                "fraction": 0.0,
                "lat": p0["lat"],
                "lon": p0["lon"],
                "time": p0.get("time"),
                "interp": False,
            })
            continue
        if d1 == 0.0 or d0 * d1 < 0:
            t = d0 / (d0 - d1)
            t_along = t0 + (t1 - t0) * t
            if line_half_len is not None and abs(t_along) > line_half_len:
                continue
            lat = p0["lat"] + (p1["lat"] - p0["lat"]) * t
            lon = p0["lon"] + (p1["lon"] - p0["lon"]) * t
            time0 = p0.get("time")
            time1 = p1.get("time")
            interp_time = None
            if t == 1.0:
                interp_time = time1
            elif time0 is not None and time1 is not None:
                interp_time = time0 + (time1 - time0) * t
            crossings.append({
                "idx0": i,
                "idx1": i + 1,
                "fraction": t,
                "lat": lat,
                "lon": lon,
                "time": interp_time,
                "interp": True,
            })
    return crossings


def prefer_forward_crossings(points, crossings, anchor, normal, lat_scale, *, require_forward=False):
    """Keep forward crossings when present, preserving legacy sparse fallbacks."""
    forward = []
    for event in crossings:
        lo, hi = event["idx0"], event["idx1"]
        if lo == hi:
            lo, hi = max(0, lo - 1), min(len(points) - 1, hi + 1)
        a, b = [_point_to_xy(points[index]["lat"], points[index]["lon"], anchor, lat_scale)
                for index in (lo, hi)]
        if (b[0] - a[0]) * normal[0] + (b[1] - a[1]) * normal[1] > 0:
            forward.append(event)
    return forward if require_forward else forward or crossings


def event_position(event):
    return event["idx0"] + event.get("fraction", 0.) * (event["idx1"] - event["idx0"])


def find_line_crossings_in_distance_window(
        points: List[Dict[str, Any]], cumulative: List[float],
        anchor: Tuple[float, float], normal: Tuple[float, float],
        center_idx: int, max_distance_m: float, lat_scale: float,
        line_half_len: Optional[float] = None,
        start_idx: int = 0, end_idx: Optional[int] = None) -> List[Dict[str, Any]]:
    """Find crossings within an along-track distance of a boundary sample.

    Cumulative distances must correspond to points in recording order.
    Optional index bounds are inclusive/exclusive. One sample beyond each
    distance bound is inspected for interpolation; the crossing itself must
    remain within max_distance_m of center_idx along the recorded trajectory.

    Args:
        points: Recorded latitude/longitude/time dictionaries.
        cumulative: Nondecreasing along-track distances in meters, one per point.
        anchor: Latitude/longitude of the crossing line anchor.
        normal: Unit normal to the line in local projected coordinates.
        center_idx: Recorded sample around which the distance cap is enforced.
        max_distance_m: Finite, nonnegative search radius along the recording.
        lat_scale: Reference latitude used for local projection.
        line_half_len: Half the finite line length in meters, or None for infinite.
        start_idx: Optional inclusive lower sample index.
        end_idx: Optional exclusive upper sample index; None uses the track end.

    Returns:
        Crossing dictionaries in recording order, with bracketing sample indices.

    Raises:
        ValueError: The cap, center index, or cumulative array length is invalid.
    """
    if not math.isfinite(max_distance_m) or max_distance_m < 0:
        raise ValueError('Crossing window maximum must be finite and nonnegative (meters).')
    if len(points) != len(cumulative):
        raise ValueError('Crossing search points and cumulative distances must have equal lengths.')
    if not points:
        return []
    if not 0 <= center_idx < len(points):
        raise ValueError('Crossing search center index is outside the recorded track.')
    center_distance = cumulative[center_idx]
    left = max(start_idx, 0, bisect.bisect_left(cumulative, center_distance - max_distance_m) - 1)
    right = min(len(points), len(points) if end_idx is None else end_idx,
                bisect.bisect_right(cumulative, center_distance + max_distance_m) + 1)
    crossings = find_line_crossings(points, anchor, normal, left, right, lat_scale, line_half_len)
    accepted = []
    for crossing in crossings:
        first, last = crossing['idx0'], crossing['idx1']
        point = points[first]
        segment_distance = haversine_distance(
            (point['lat'], point['lon']), (points[last]['lat'], points[last]['lon']))
        fraction = 0.0 if segment_distance == 0 else min(1.0, haversine_distance(
            (point['lat'], point['lon']), (crossing['lat'], crossing['lon'])) / segment_distance)
        position = cumulative[first] + fraction * (cumulative[last] - cumulative[first])
        if abs(position - center_distance) <= max_distance_m + 1e-6:
            accepted.append(crossing)
    return accepted


def crossing_distance_along_track(points: List[Dict[str, Any]], cumulative: List[float],
                                   crossing: Dict[str, Any]) -> float:
    """Locate an interpolated crossing along its original recorded edge in meters."""
    if 'along_track_m' in crossing:
        # Trap chord midpoints need not lie on the original bent trajectory.
        return crossing['along_track_m']
    first, last = crossing['idx0'], crossing['idx1']
    a, b = points[first], points[last]
    edge_m = haversine_distance((a['lat'], a['lon']), (b['lat'], b['lon']))
    fraction = (0.0 if edge_m == 0 else min(1.0, haversine_distance(
        (a['lat'], a['lon']), (crossing['lat'], crossing['lon'])) / edge_m))
    return cumulative[first] + fraction * (cumulative[last] - cumulative[first])


ShapeInterval = namedtuple("ShapeInterval", "start_position finish_position start_m finish_m start_time finish_time start end")


def shape_interval(points, cumulative, start, end, start_cross, finish_cross):
    """Resolve crossing events and raw export brackets for a forward interval."""
    def boundary(index, event):
        if event is None:
            return float(index), cumulative[index], points[index].get("time")
        left, right = event["idx0"], event["idx1"]
        fraction = event.get("fraction", 0.0)
        return (left + fraction * (right - left),
                cumulative[left] + fraction * (cumulative[right] - cumulative[left]),
                event.get("time"))

    a, da, ta = boundary(start, start_cross)
    b, db, tb = boundary(end - 1, finish_cross)
    if a >= b or da >= db:
        return None
    return ShapeInterval(a, b, da, db, ta, tb,
                         start_cross["idx0"] if start_cross else start,
                         finish_cross["idx1"] + 1 if finish_cross else end)


def shape_interval_points(points, interval):
    """Clip the original polyline at the two fractional crossing positions."""
    def sample(position):
        left = math.floor(position)
        fraction = position - left
        if not fraction:
            return points[left]
        a, b = points[left:left + 2]
        return {key: a[key] + fraction * (b[key] - a[key]) for key in ("lat", "lon")}

    a, b = interval.start_position, interval.finish_position
    return [sample(a), *points[math.floor(a) + 1:math.ceil(b)], sample(b)]


def distance_window_bounds(cumulative: List[float], center_idx: int,
                           radius_m: float) -> Tuple[int, int]:
    """Return independent inclusive/exclusive original-sample bounds in meters.

    The cumulative sequence is nondecreasing, with one entry per sample. A zero
    radius includes colocated samples; negative or nonfinite radii are invalid.
    This selects candidate samples, so it adds no samples outside the radius.
    Crossing interpolation uses its separate bracketing-aware search helper.
    """
    if not math.isfinite(radius_m) or radius_m < 0:
        raise ValueError('Distance window radius must be finite and nonnegative.')
    if not 0 <= center_idx < len(cumulative):
        raise ValueError('Distance window center is outside the recorded track.')
    position = cumulative[center_idx]
    return (bisect.bisect_left(cumulative, position - radius_m),
            bisect.bisect_right(cumulative, position + radius_m))


def find_line_crossings_in_time_window(
        points: List[Dict[str, Any]], cumulative: List[float],
        anchor: Tuple[float, float], normal: Tuple[float, float],
        center_idx: int, max_distance_m: float, lat_scale: float,
        window_s: float, line_half_len: Optional[float] = None) -> List[Dict[str, Any]]:
    """Apply a local seconds window to interpolated, distance-capped crossings.

    All original edges within the independent meter cap are inspected, including
    brackets outside the seconds window. Actual timestamps determine eligibility;
    no median interval or nominal recording frequency is used. A nonpositive
    window disables the time limit. Missing timestamps or reversed bracket times
    fall back to the meter limit for the affected crossing, logged at DEBUG.
    """
    if not math.isfinite(window_s):
        raise ValueError('Crossing time window must be finite.')
    crossings = find_line_crossings_in_distance_window(
        points, cumulative, anchor, normal, center_idx, max_distance_m,
        lat_scale, line_half_len)
    center_time = points[center_idx].get('time') if points else None
    if window_s <= 0 or center_time is None:
        return crossings
    accepted = []
    for crossing in crossings:
        t0 = points[crossing['idx0']].get('time')
        t1 = points[crossing['idx1']].get('time')
        stamp = crossing.get('time')
        if stamp is None or t0 is None or t1 is None or t1 < t0:
            logging.debug('Crossing time window unavailable at [%d,%d]; using meter cap.',
                          crossing['idx0'], crossing['idx1'])
            accepted.append(crossing)
        elif abs((stamp - center_time).total_seconds()) <= window_s + 1e-6:
            accepted.append(crossing)
    return accepted


def select_crossing_window(refined: Tuple[int, int], original: Tuple[int, int],
                            evaluate: Any, endpoint_margin_m: float) -> Tuple[Tuple[int, int], Tuple[Any, ...], bool]:
    """Retain original crossing events when refinement loses an end.

    The evaluator applies the same configured time/distance crossing searches to
    either window and returns (start_coords, end_coords, start_diff, end_diff,
    start_crossing, end_crossing). An original DTW candidate must strictly add
    a crossing without losing any refined crossing, retain acceptable endpoint
    distances, and produce a forward interval. An unobserved end uses its
    original sample boundary. This never expands caps or shares candidates.
    """
    metrics = evaluate(*refined)
    if refined != original and (metrics[4] is None or metrics[5] is None):
        original_metrics = evaluate(*original)
        refined_mask = int(metrics[4] is not None) | (int(metrics[5] is not None) << 1)
        original_mask = int(original_metrics[4] is not None) | (int(original_metrics[5] is not None) << 1)
        if (original_mask != refined_mask and original_mask & refined_mask == refined_mask
                and original_metrics[2] <= endpoint_margin_m
                and original_metrics[3] <= endpoint_margin_m):
            start, finish = original_metrics[4:6]
            start_position = (start['idx0'] + start.get('fraction', 0.) * (start['idx1'] - start['idx0'])
                              if start is not None else float(original[0]))
            end_position = (finish['idx0'] + finish.get('fraction', 0.) * (finish['idx1'] - finish['idx0'])
                            if finish is not None else float(original[1] - 1))
            if end_position > start_position:
                return original, original_metrics, True
    return refined, metrics, False


def _circle_visits(recorded_points: List[Dict[str, Any]],
                   center: Tuple[float, float], radius_m: float,
                   include_touches: bool = False) -> List[Tuple[float, float]]:
    """Return inside intervals on the original polyline as fractional sample indices.

    A local spherical-Earth tangent plane uses the same radius as haversine_distance.
    Positive-length intervals are merged across edges, including stationary samples;
    a tangent contact alone is not an entry unless include_touches is requested
    for trap timing. No recorded samples are discarded.
    """
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError('Marker circle radius must be finite and positive.')
    scale = 6371000.0 * math.pi / 180.0
    cos_lat = math.cos(math.radians(center[0]))
    xy = [((p['lon'] - center[1]) * scale * cos_lat,
           (p['lat'] - center[0]) * scale) for p in recorded_points]
    visits: List[Tuple[float, float]] = []
    for i, ((x, y), (u, v)) in enumerate(zip(xy, xy[1:])):
        dx, dy = u - x, v - y
        aa = dx * dx + dy * dy
        cc = x * x + y * y - radius_m * radius_m
        if aa <= 1e-24:
            if cc >= 0 and not (include_touches and abs(cc) <= 1e-10):
                continue
            lo, hi = 0.0, 1.0
        else:
            bb = 2.0 * (x * dx + y * dy)
            disc = bb * bb - 4.0 * aa * cc
            tolerance = 1e-12 * aa * radius_m * radius_m
            if disc <= tolerance:
                if not include_touches or disc < -tolerance:
                    continue
                disc = 0.0
            root = math.sqrt(disc)
            lo = max(0.0, (-bb - root) / (2.0 * aa))
            hi = min(1.0, (-bb + root) / (2.0 * aa))
        if hi - lo <= 1e-10:
            if not include_touches or hi < lo - 1e-10:
                continue
            lo = hi = max(0.0, min(1.0, (lo + hi) / 2.0))
        start, end = i + lo, i + hi
        if visits and start <= visits[-1][1] + 1e-9:
            visits[-1] = (visits[-1][0], end)
        else:
            visits.append((start, end))
    return visits


def _circle_event(recorded_points: List[Dict[str, Any]], position: float) -> Dict[str, Any]:
    """Interpolate a circle boundary event using its original bracketing samples."""
    idx0 = min(len(recorded_points) - 2, max(0, int(math.floor(position))))
    idx1 = idx0 + 1
    t = max(0.0, min(1.0, position - idx0))
    p0, p1 = recorded_points[idx0], recorded_points[idx1]
    time0, time1 = p0.get('time'), p1.get('time')
    timestamp = time0 + (time1 - time0) * t if time0 is not None and time1 is not None else None
    return dict(idx0=idx0, idx1=idx1,
                lat=p0['lat'] + t * (p1['lat'] - p0['lat']),
                lon=p0['lon'] + t * (p1['lon'] - p0['lon']),
                time=timestamp, interp=True)


def _circle_midpoint(points: List[Dict[str, Any]], cumulative: List[float],
                     lo: float, hi: float) -> Dict[str, Any]:
    """Return the chord/time midpoint of a complete trap visit.

    Coordinates average the interpolated entry/exit, even on a bent passage.
    Original time brackets and along-track distance locate the timing event on
    the recording independently of that virtual coordinate. Without usable
    timestamps the mapping uses half the visit's along-track distance.
    """
    entry, exit_event = _circle_event(points, lo), _circle_event(points, hi)
    entry_m = crossing_distance_along_track(points, cumulative, entry)
    exit_m = crossing_distance_along_track(points, cumulative, exit_event)
    target_m = (entry_m + exit_m) / 2.0
    index = min(len(points)-2, max(0, bisect.bisect_right(cumulative, target_m)-1))
    edge_m = cumulative[index+1]-cumulative[index]
    position = index + (target_m-cumulative[index])/edge_m if edge_m > 0 else lo
    stamp = None
    if entry['time'] is not None and exit_event['time'] is not None and exit_event['time'] >= entry['time']:
        stamp = entry['time'] + (exit_event['time']-entry['time'])/2
        times = [points[i].get('time') for i in range(entry['idx0'], exit_event['idx1']+1)]
        if all(t is not None for t in times) and all(a <= b for a,b in zip(times,times[1:])):
            for i in range(entry['idx0'], exit_event['idx1']):
                a, b = points[i]['time'], points[i+1]['time']
                if a <= stamp <= b and b > a:
                    position = i + (stamp-a).total_seconds()/(b-a).total_seconds()
                    break
    position = min(hi, max(lo, position))
    event = _circle_event(points, position)
    fraction = position-event['idx0']
    event.update(lat=(entry['lat']+exit_event['lat'])/2,
                 lon=(entry['lon']+exit_event['lon'])/2, time=stamp,
                 position=position, trap_midpoint=True, entry=entry, exit=exit_event,
                 along_track_m=cumulative[event['idx0']] + fraction *
                 (cumulative[event['idx1']]-cumulative[event['idx0']]))
    return event


def _circle_marker_events(points: List[Dict[str, Any]], cumulative: List[float],
                          center: Tuple[float, float], radius: float,
                          timing: str) -> Tuple[List[Tuple[float, float]], List[Dict[str, Any]]]:
    """Build midpoint/entry/exit events and retain visits for re-entry checks."""
    midpoint = timing == 'midpoint'
    visits = _circle_visits(points, center, radius, include_touches=midpoint)
    scale = 6371000.*math.pi/180.
    cos_lat = math.cos(math.radians(center[0]))
    def xy(index):
        return ((points[index]['lon']-center[1])*scale*cos_lat,
                (points[index]['lat']-center[0])*scale)
    first, last = xy(0), xy(len(points)-1)
    first_on = abs(math.hypot(*first)-radius) <= 1e-6
    last_on = abs(math.hypot(*last)-radius) <= 1e-6
    def direction(index):
        # Skip stationary endpoint samples when deciding whether a boundary
        # intersection is entry or exit. No extrapolation beyond the record.
        x,y = xy(index)
        others = range(1,len(points)) if index == 0 else range(len(points)-2,-1,-1)
        for other in others:
            u,v = xy(other)
            dx,dy = (u-x,v-y) if index == 0 else (x-u,y-v)
            if dx*dx+dy*dy > 1e-24:
                return x*dx+y*dy
        return None
    first_direction = direction(0) if first_on else None
    last_direction = direction(len(points)-1) if last_on else None
    if not midpoint:
        # Reuse strict inside visits for ordinary endpoints: a stationary
        # tangent interval must not become a start/finish crossing.
        x,y = first; u,v = xy(1)
        if timing == 'exit' and first_on and x*(u-x)+y*(v-y) > 1e-9:
            visits.insert(0,(0.,0.))
        x,y = last; u,v = xy(len(points)-2)
        if timing == 'entry' and last_on and x*(u-x)+y*(v-y) > 1e-9:
            visits.append((float(len(points)-1),float(len(points)-1)))
    kept, events = [], []
    for lo, hi in visits:
        visit_index = len(kept)
        kept.append((lo,hi))
        if midpoint:
            entry_known = lo > 1e-9 or (first_on and first_direction is not None and first_direction <= 1e-9)
            exit_known = hi < len(points)-1-1e-9 or (last_on and last_direction is not None and last_direction >= -1e-9)
        else:
            entry_known = lo > 1e-9 or first_on
            exit_known = hi < len(points)-1-1e-9 or last_on
        if timing == 'midpoint':
            if not entry_known or not exit_known:
                continue
            event = _circle_midpoint(points,cumulative,lo,hi)
        else:
            if not (exit_known if timing == 'exit' else entry_known):
                continue
            position = hi if timing == 'exit' else lo
            event = _circle_event(points,position)
            event['position'] = position
        events.append(dict(visit_index=visit_index,lo=lo,hi=hi,event=event))
    return kept,events


def _find_trap_pair_matches(points: List[Dict[str, Any]],
                            start_center: Tuple[float, float], finish_center: Tuple[float, float],
                            start_radius: float, finish_radius: float,
                            start_trap: bool, finish_trap: bool,
                            circle_cache: Optional[Dict[Any, Any]] = None,
                            cumulative: Optional[List[float]] = None) -> List[Any]:
    """Pair visit-aware trap midpoint events without changing ordinary endpoints.

    Re-entry into the start circle invalidates an earlier start. The first next
    finish event is used, and a previous finish visit may not overlap the start.
    Complete midpoint visits can overlap spatially; their event order must be
    strictly forward. The cache is local to one recorded/reference pairing.
    """
    if len(points) < 2:
        return []
    if cumulative is None:
        cumulative = [0.]
        for a,b in zip(points,points[1:]):
            cumulative.append(cumulative[-1]+haversine_distance((a['lat'],a['lon']),(b['lat'],b['lon'])))
    cache = {} if circle_cache is None else circle_cache
    def records(center, radius, timing):
        key = (center,radius,timing)
        if key not in cache:
            cache[key] = _circle_marker_events(points,cumulative,center,radius,timing)
        return cache[key]
    start_visits, starts = records(start_center,start_radius,'midpoint' if start_trap else 'exit')
    finish_visits, finishes = records(finish_center,finish_radius,'midpoint' if finish_trap else 'entry')
    result, next_start = [], -1.0
    finish_index = 0
    for start in starts:
        sc = start['event']; position = sc['position']
        if position < next_start:
            continue
        while finish_index < len(finishes) and finishes[finish_index]['event']['position'] <= position+1e-9:
            finish_index += 1
        if finish_index == len(finishes):
            break
        finish = finishes[finish_index]; ec = finish['event']
        visit_index = start['visit_index']
        if visit_index+1 < len(start_visits) and start_visits[visit_index+1][0] <= ec['position']+1e-9:
            continue
        if finish['visit_index'] > 0 and finish_visits[finish['visit_index']-1][1] >= position-1e-9:
            continue
        s_distance = haversine_distance((sc['lat'],sc['lon']),start_center)
        e_distance = haversine_distance((ec['lat'],ec['lon']),finish_center)
        result.append((sc['idx0'],ec['idx1']+1,sc,ec,
                       s_distance if start_trap else abs(s_distance-start_radius),
                       e_distance if finish_trap else abs(e_distance-finish_radius)))
        next_start = ec['position']
    return result


def _prefix_counts(flags: List[bool]) -> List[int]:
    pref = [0] * (len(flags) + 1)
    for i, flag in enumerate(flags, start=1):
        pref[i] = pref[i - 1] + (1 if flag else 0)
    return pref


def _count_true(pref: List[int], start_idx: int, end_idx_exclusive: int) -> int:
    if end_idx_exclusive <= start_idx:
        return 0
    return pref[end_idx_exclusive] - pref[start_idx]


def _find_point_pair_matches(recorded_points: List[Dict[str, Any]],
                             start_center: Tuple[float, float],
                             finish_center: Tuple[float, float],
                             start_radius_m: float,
                             finish_radius_m: float) -> List[Tuple[int, int, Dict[str, Any], Dict[str, Any], float, float]]:
    n = len(recorded_points)
    if n < 2:
        return []
    start_visits = _circle_visits(recorded_points, start_center, start_radius_m)
    finish_visits = _circle_visits(recorded_points, finish_center, finish_radius_m)
    # Fractional positions, rather than sample indices, order events even when
    # both circles and a start re-entry occur between the same two samples.
    events = []
    for role, visits in (('start', start_visits), ('finish', finish_visits)):
        for lo, hi in visits:
            if lo > 1e-9:
                events.append((lo, role, 'enter'))
            if hi < n - 1 - 1e-9:
                events.append((hi, role, 'exit'))
    # A boundary can coincide with a recording endpoint, leaving no positive
    # inside interval on that side. Recognize directed departures/arrivals,
    # but not tangent contact, without extrapolating the recording.
    scale = 6371000.0 * math.pi / 180.0
    for role, center, radius in (('start', start_center, start_radius_m),
                                 ('finish', finish_center, finish_radius_m)):
        cos_lat = math.cos(math.radians(center[0]))
        for idx, other, action in ((0, 1, 'exit'), (n - 1, n - 2, 'enter')):
            point, neighbor = recorded_points[idx], recorded_points[other]
            x = (point['lon'] - center[1]) * scale * cos_lat
            y = (point['lat'] - center[0]) * scale
            dx = (neighbor['lon'] - point['lon']) * scale * cos_lat
            dy = (neighbor['lat'] - point['lat']) * scale
            if abs(math.hypot(x, y) - radius) <= 1e-7 and x * dx + y * dy > 1e-9:
                events.append((float(idx), role, action))
    events.sort()
    finish_inside = bool(finish_visits and finish_visits[0][0] <= 1e-9)
    pending = None
    matches = []
    for position, role, action in events:
        if role == 'start':
            if action == 'enter':
                pending = None
            elif not finish_inside:
                pending = position
        elif action == 'exit':
            finish_inside = False
        else:
            finish_inside = True
            if pending is not None and position > pending + 1e-9:
                sc = _circle_event(recorded_points, pending)
                ec = _circle_event(recorded_points, position)
                end_idx = ec['idx1'] + 1
                # Include both brackets when the entire passage fits in one edge.
                start_idx = sc['idx0']
                s_error = abs(haversine_distance((sc['lat'], sc['lon']), start_center) - start_radius_m)
                e_error = abs(haversine_distance((ec['lat'], ec['lon']), finish_center) - finish_radius_m)
                matches.append((start_idx, end_idx, sc, ec, s_error, e_error))
            pending = None
    return matches


def _line_geometry(line_pts: Tuple[Dict[str, Any], Dict[str, Any]]) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    p0, p1 = line_pts
    anchor = ((p0["lat"] + p1["lat"]) / 2.0, (p0["lon"] + p1["lon"]) / 2.0)
    lat_scale = anchor[0]
    x0, y0 = _point_to_xy(p0["lat"], p0["lon"], anchor, lat_scale)
    x1, y1 = _point_to_xy(p1["lat"], p1["lon"], anchor, lat_scale)
    dx = x1 - x0
    dy = y1 - y0
    half_len = 0.5 * math.hypot(dx, dy)
    norm = math.hypot(dx, dy)
    if norm == 0:
        normal = (1.0, 0.0)
    else:
        # Normal perpendicular to the line direction.
        normal = (dy / norm, -dx / norm)
    return anchor, normal, lat_scale, half_len


def _distance_to_line(point: Tuple[float, float],
                      anchor: Tuple[float, float],
                      normal: Tuple[float, float],
                      lat_scale: float) -> float:
    x, y = _point_to_xy(point[0], point[1], anchor, lat_scale)
    return abs(x * normal[0] + y * normal[1])


def _find_line_mode_matches(recorded_points: List[Dict[str, Any]],
                            start_line: Tuple[Dict[str, Any], Dict[str, Any]],
                            finish_line: Tuple[Dict[str, Any], Dict[str, Any]]) -> List[Tuple[int, int, Dict[str, Any], Dict[str, Any], float, float]]:
    n = len(recorded_points)
    if n < 2:
        return []
    s_anchor, s_normal, s_lat_scale, s_half_len = _line_geometry(start_line)
    e_anchor, e_normal, e_lat_scale, e_half_len = _line_geometry(finish_line)
    start_crossings = find_line_crossings(recorded_points, s_anchor, s_normal, 0, n - 1, s_lat_scale, s_half_len)
    finish_crossings = find_line_crossings(recorded_points, e_anchor, e_normal, 0, n - 1, e_lat_scale, e_half_len)
    if not start_crossings or not finish_crossings:
        return []

    matches: List[Tuple[int, int, Dict[str, Any], Dict[str, Any], float, float]] = []
    next_allowed_start = 0
    f_idx = 0
    s_idx = 0
    while s_idx < len(start_crossings):
        sc = start_crossings[s_idx]
        s_point_idx = sc["idx1"]
        if s_point_idx < next_allowed_start:
            s_idx += 1
            continue
        while f_idx < len(finish_crossings) and finish_crossings[f_idx]["idx0"] <= s_point_idx:
            f_idx += 1
        if f_idx >= len(finish_crossings):
            break
        ec = finish_crossings[f_idx]
        # Start line must not be crossed again before finish.
        next_start_before_finish = None
        for i in range(s_idx + 1, len(start_crossings)):
            if start_crossings[i]["idx0"] < ec["idx0"]:
                next_start_before_finish = i
                break
            if start_crossings[i]["idx0"] >= ec["idx0"]:
                break
        if next_start_before_finish is not None:
            s_idx = next_start_before_finish
            continue

        end_idx = min(n, ec["idx1"] + 1)
        if end_idx > s_point_idx:
            s_line_err = _distance_to_line((sc["lat"], sc["lon"]), s_anchor, s_normal, s_lat_scale)
            e_line_err = _distance_to_line((ec["lat"], ec["lon"]), e_anchor, e_normal, e_lat_scale)
            matches.append((s_point_idx, end_idx, sc, ec, s_line_err, e_line_err))
            next_allowed_start = end_idx
        s_idx += 1
    return matches


def _build_point_mode_variants(seg_filename: str,
                               start_point: Dict[str, Any],
                               finish_point: Dict[str, Any],
                               trap_points: List[Tuple[str, Dict[str, Any], int]],
                               start_radius_m: float,
                               finish_radius_m: float,
                               trap_radius_m: float) -> List[Dict[str, Any]]:
    variants: List[Dict[str, Any]] = []
    variants.append({
        "segment_name": seg_filename,
        "pair_label": "start->finish",
        "start_center": (start_point["lat"], start_point["lon"]),
        "finish_center": (finish_point["lat"], finish_point["lon"]),
        "start_radius_m": start_radius_m,
        "finish_radius_m": finish_radius_m,
        "is_full": True,
    })
    if trap_points:
        chain: List[Tuple[str, Dict[str, Any], float]] = [("start", start_point, start_radius_m)]
        for trap_name, trap_point, _ in trap_points:
            chain.append((trap_name, trap_point, trap_radius_m))
        chain.append(("finish", finish_point, finish_radius_m))
        for idx in range(len(chain) - 1):
            left_name, left_point, left_radius = chain[idx]
            right_name, right_point, right_radius = chain[idx + 1]
            pair_label = f"{left_name}->{right_name}"
            segment_name = f"{seg_filename}:{pair_label}"
            variants.append({
                "segment_name": segment_name,
                "pair_label": pair_label,
                "start_center": (left_point["lat"], left_point["lon"]),
                "finish_center": (right_point["lat"], right_point["lon"]),
                "start_radius_m": left_radius,
                "finish_radius_m": right_radius,
                "start_trap": idx > 0,
                "finish_trap": idx < len(chain)-2,
                "is_full": False,
            })
    return variants


def find_marker_mode_matches(recorded_points: List[Dict[str, Any]],
                             ref_def: Dict[str, Any],
                             args: Any,
                             seg_filename: str) -> List[Dict[str, Any]]:
    mode = ref_def.get("mode", "shape")
    if mode not in ("point", "line", "hybrid"):
        return []

    base_marker_radius = max(0.1, float(args.marker_circle_m))
    start_radius = _resolve_marker_radius(base_marker_radius, float(args.marker_start_circle_m))
    finish_radius = _resolve_marker_radius(base_marker_radius, float(args.marker_finish_circle_m))
    trap_radius = _resolve_marker_radius(base_marker_radius, float(args.marker_trap_circle_m))
    shape_points = ref_def.get("shape_points", [])
    ref_shape_distance = compute_total_distance(shape_points) if len(shape_points) >= 2 else 0.0

    point_candidates: List[Dict[str, Any]] = []
    start_point = ref_def.get("start_point")
    finish_point = ref_def.get("finish_point")
    trap_points = ref_def.get("trap_points", [])
    if mode in ("point", "hybrid") and start_point and finish_point:
        circle_cache: Dict[Any, Any] = {}
        marker_cumulative = [0.]
        if trap_points:
            for a,b in zip(recorded_points,recorded_points[1:]):
                marker_cumulative.append(marker_cumulative[-1]+haversine_distance(
                    (a['lat'],a['lon']),(b['lat'],b['lon'])))
        for variant in _build_point_mode_variants(
            seg_filename,
            start_point,
            finish_point,
            trap_points,
            start_radius,
            finish_radius,
            trap_radius,
        ):
            if variant.get('start_trap') or variant.get('finish_trap'):
                raw_matches = _find_trap_pair_matches(
                    recorded_points,variant['start_center'],variant['finish_center'],
                    variant['start_radius_m'],variant['finish_radius_m'],
                    variant.get('start_trap',False),variant.get('finish_trap',False),
                    circle_cache,marker_cumulative)
            else:
                raw_matches = _find_point_pair_matches(
                    recorded_points, variant['start_center'], variant['finish_center'],
                    variant['start_radius_m'], variant['finish_radius_m'])
            for (s_idx, e_idx, s_cross, e_cross, s_err, e_err) in raw_matches:
                for role, event in (('start',s_cross),('finish',e_cross)):
                    if event.get('trap_midpoint'):
                        logging.info("Trap midpoint for '%s' (%s): entry=%s exit=%s midpoint=%s time_brackets=[%d,%d]",
                                     variant['segment_name'],role,event['entry'].get('time'),
                                     event['exit'].get('time'),event.get('time'),event['idx0'],event['idx1'])
                point_candidates.append({
                    "segment_name": variant["segment_name"],
                    "pair_label": variant["pair_label"],
                    "start_index": s_idx,
                    "end_index": e_idx,
                    "start_crossing": s_cross,
                    "end_crossing": e_cross,
                    "start_diff": s_err,
                    "end_diff": e_err,
                    "ref_start_coords": variant["start_center"],
                    "ref_end_coords": variant["finish_center"],
                    "ref_distance": ref_shape_distance if variant["is_full"] and ref_shape_distance > 0 else haversine_distance(
                        variant["start_center"], variant["finish_center"]
                    ),
                    "dtw_avg": 0.0,
                    "mode_kind": "point",
                    "length_boundary_allowance_m": variant["start_radius_m"] + variant["finish_radius_m"],
                    "start_line": None,
                    "finish_line": None,
                })

    line_candidates: List[Dict[str, Any]] = []
    start_line = ref_def.get("start_line")
    finish_line = ref_def.get("finish_line")
    if mode in ("line", "hybrid") and start_line and finish_line:
        s_anchor = ((start_line[0]["lat"] + start_line[1]["lat"]) / 2.0, (start_line[0]["lon"] + start_line[1]["lon"]) / 2.0)
        e_anchor = ((finish_line[0]["lat"] + finish_line[1]["lat"]) / 2.0, (finish_line[0]["lon"] + finish_line[1]["lon"]) / 2.0)
        raw_line_matches = _find_line_mode_matches(recorded_points, start_line, finish_line)
        for (s_idx, e_idx, s_cross, e_cross, s_err, e_err) in raw_line_matches:
            line_candidates.append({
                "segment_name": seg_filename,
                "pair_label": "start->finish(line)",
                "start_index": s_idx,
                "end_index": e_idx,
                "start_crossing": s_cross,
                "end_crossing": e_cross,
                "start_diff": s_err,
                "end_diff": e_err,
                "ref_start_coords": s_anchor,
                "ref_end_coords": e_anchor,
                "ref_distance": ref_shape_distance if ref_shape_distance > 0 else haversine_distance(s_anchor, e_anchor),
                "dtw_avg": 0.0,
                "mode_kind": "line",
                "start_line": start_line,
                "finish_line": finish_line,
            })

    if mode == "point":
        return point_candidates
    if mode == "line":
        return line_candidates

    # hybrid: point mode with additional line gate for full start->finish windows
    if not point_candidates or not line_candidates:
        return []
    hybrid_matches: List[Dict[str, Any]] = []
    for candidate in point_candidates:
        pair_label = candidate.get("pair_label", "")
        if pair_label != "start->finish":
            hybrid_matches.append(candidate)
            continue
        best_overlap = 0
        best_line: Optional[Dict[str, Any]] = None
        for line_c in line_candidates:
            overlap = _window_overlap(
                candidate["start_index"], candidate["end_index"],
                line_c["start_index"], line_c["end_index"],
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_line = line_c
        if best_line is None or best_overlap <= 0:
            continue
        candidate["start_line"] = best_line.get("start_line")
        candidate["finish_line"] = best_line.get("finish_line")
        hybrid_matches.append(candidate)
    return hybrid_matches

def compute_bounding_box(points: List[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    """Compute the bounding box (min_lat, max_lat, min_lon, max_lon) for a set of points."""
    lats = [p['lat'] for p in points]
    lons = [p['lon'] for p in points]
    return (min(lats), max(lats), min(lons), max(lons))

def compute_rhomboid_extents(points: List[Dict[str, Any]],
                             lat_scale_ref: float,
                             margin_m: float = 0.0) -> Optional[Tuple[float, float, float, float]]:
    """
    Compute diamond (rhomboid) extents using x+y and x-y slabs.
    Returns (minsum, maxsum, mindiff, maxdiff) in meters.
    """
    if not points:
        return None
    meters_per_deg = 111320.0
    cos_lat = math.cos(math.radians(lat_scale_ref))
    minsum = mindiff = float("inf")
    maxsum = maxdiff = float("-inf")
    for pt in points:
        x = pt["lon"] * cos_lat * meters_per_deg
        y = pt["lat"] * meters_per_deg
        s = x + y
        d = x - y
        minsum = min(minsum, s)
        maxsum = max(maxsum, s)
        mindiff = min(mindiff, d)
        maxdiff = max(maxdiff, d)
    if margin_m > 0:
        minsum -= margin_m
        maxsum += margin_m
        mindiff -= margin_m
        maxdiff += margin_m
    return (minsum, maxsum, mindiff, maxdiff)

def rhomboid_extents_overlap(a: Tuple[float, float, float, float],
                             b: Tuple[float, float, float, float]) -> bool:
    return not (a[1] < b[0] or a[0] > b[1] or a[3] < b[2] or a[2] > b[3])

def compute_octagon_extents(points: List[Dict[str, Any]],
                            lat_scale_ref: float,
                            margin_m: float = 0.0) -> Optional[Tuple[float, float, float, float, float, float, float, float]]:
    """
    Compute coarse octagon extents using x/y, x+y, x-y slabs.
    Returns (minx, maxx, miny, maxy, minsum, maxsum, mindiff, maxdiff).
    """
    if not points:
        return None
    meters_per_deg = 111320.0
    cos_lat = math.cos(math.radians(lat_scale_ref))
    minx = miny = float("inf")
    maxx = maxy = float("-inf")
    minsum = mindiff = float("inf")
    maxsum = maxdiff = float("-inf")
    for pt in points:
        x = pt["lon"] * cos_lat * meters_per_deg
        y = pt["lat"] * meters_per_deg
        minx = min(minx, x)
        maxx = max(maxx, x)
        miny = min(miny, y)
        maxy = max(maxy, y)
        s = x + y
        d = x - y
        minsum = min(minsum, s)
        maxsum = max(maxsum, s)
        mindiff = min(mindiff, d)
        maxdiff = max(maxdiff, d)
    if margin_m > 0:
        minx -= margin_m
        maxx += margin_m
        miny -= margin_m
        maxy += margin_m
        minsum -= margin_m
        maxsum += margin_m
        mindiff -= margin_m
        maxdiff += margin_m
    return (minx, maxx, miny, maxy, minsum, maxsum, mindiff, maxdiff)

def octagon_extents_overlap(a: Tuple[float, float, float, float, float, float, float, float],
                            b: Tuple[float, float, float, float, float, float, float, float]) -> bool:
    return not (
        a[1] < b[0] or a[0] > b[1] or
        a[3] < b[2] or a[2] > b[3] or
        a[5] < b[4] or a[4] > b[5] or
        a[7] < b[6] or a[6] > b[7]
    )

def expand_bounding_box(bbox: Tuple[float, float, float, float], margin_m: float = 30) -> Tuple[float, float, float, float]:
    """Expand a bounding box by margin_m meters."""
    min_lat, max_lat, min_lon, max_lon = bbox
    margin_deg_lat = margin_m / 111000
    avg_lat = (min_lat + max_lat) / 2
    margin_deg_lon = margin_m / (111000 * math.cos(math.radians(avg_lat)))
    return (min_lat - margin_deg_lat, max_lat + margin_deg_lat, min_lon - margin_deg_lon, max_lon + margin_deg_lon)

def point_in_bbox(point: Dict[str, Any], bbox: Tuple[float, float, float, float]) -> bool:
    """Return True if the point lies within the given bounding box."""
    lat, lon = point['lat'], point['lon']
    min_lat, max_lat, min_lon, max_lon = bbox
    return (min_lat <= lat <= max_lat) and (min_lon <= lon <= max_lon)

def adjust_boundaries(recorded_points: List[Dict[str, Any]],
                      current_index: int,
                      ref_coord: Tuple[float, float],
                      window: int = 20) -> int:
    """
    Adjust a boundary index within ±window points to locate the point in recorded_points closest to ref_coord.
    """
    best_idx = current_index
    best_dist = haversine_distance((recorded_points[current_index]['lat'], recorded_points[current_index]['lon']), ref_coord)
    start_search = max(0, current_index - window)
    end_search = min(len(recorded_points) - 1, current_index + window)
    for i in range(start_search, end_search + 1):
        d = haversine_distance((recorded_points[i]['lat'], recorded_points[i]['lon']), ref_coord)
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx

def refine_endpoint_boundary(recorded_points: List[Dict[str, Any]],
                             candidate_index: int,
                             ref_sub: List[Tuple[float, float]],
                             L: int,
                             window: float,
                             is_start: bool,
                             shape_mode: str,
                             lat_scale_ref: float,
                             ref_coord: Tuple[float, float],
                             spatial_weight: float,
                             rec_cum_dists: Optional[List[float]] = None,
                             distance_sampler: Any = None,
                             context_length_m: Optional[float] = None) -> int:
    """
    Refine a single endpoint (start if is_start True, else end) via a local sliding window.
    Candidate contexts cover context_length_m and use L comparison samples.
    Pass the original physical extent explicitly when ref_sub was resampled:
    its chords can shorten or collapse across curves/repetitions. Legacy callers
    without an extent use the measured ref_sub polyline length. Boundaries remain original indices inside ±window meters.
    An optional per-reference distance sampler reuses comparison copies/mappings.
    Shape scoring and spatial penalty are unchanged.
    """
    best_idx = candidate_index
    best_cost = float('inf')
    ref_shape = build_shape_sequence(ref_sub, shape_mode, lat_scale_ref)
    if rec_cum_dists is None:
        rec_cum_dists = [0.0]
        for previous, point in zip(recorded_points, recorded_points[1:]):
            rec_cum_dists.append(rec_cum_dists[-1] + haversine_distance(
                (previous['lat'], previous['lon']), (point['lat'], point['lon'])))
    left, right = distance_window_bounds(rec_cum_dists, candidate_index, window)
    if distance_sampler is None:
        distance_sampler = make_distance_sampler(recorded_points, rec_cum_dists)
    context_m = (context_length_m if context_length_m is not None else
                 sum(haversine_distance(a, b) for a, b in zip(ref_sub, ref_sub[1:])))
    candidate_range = range(left, min(len(recorded_points), right))
    for i in candidate_range:
        if is_start:
            lo, hi = rec_cum_dists[i], rec_cum_dists[i] + context_m
            if hi > rec_cum_dists[len(recorded_points) - 1] + 1e-6:
                continue
        else:
            lo, hi = rec_cum_dists[i] - context_m, rec_cum_dists[i]
            if lo < -1e-6:
                continue
        candidate_resampled, _source_positions = distance_sampler(max(0.,lo),hi,L)
        cand_shape = build_shape_sequence(candidate_resampled, shape_mode, lat_scale_ref)
        min_len = min(len(cand_shape), len(ref_shape))
        if min_len == 0:
            continue
        shape_cost = sum(_vector_distance(cand_shape[k], ref_shape[k]) for k in range(min_len))
        if is_start:
            spatial_dist = haversine_distance(
                (recorded_points[i]['lat'], recorded_points[i]['lon']),
                ref_coord
            )
        else:
            spatial_dist = haversine_distance(
                (recorded_points[i]['lat'], recorded_points[i]['lon']),
                ref_coord
            )
        cost = shape_cost + spatial_weight * spatial_dist
        if cost < best_cost:
            best_cost = cost
            best_idx = i
    return best_idx

def refine_boundaries_iteratively(recorded_points: List[Dict[str, Any]],
                                  initial_start: int,
                                  initial_end: int,
                                  ref_start_coord: Tuple[float, float],
                                  ref_end_coord: Tuple[float, float],
                                  ref_total_distance: float,
                                  rec_cum_dists: List[float],
                                  iterative_window_start: float,
                                  iterative_window_end: float,
                                  penalty_weight: float = 1.0) -> Tuple[int, int]:
    """
    Refine boundaries within independent meter windows on original samples.
    
    The cost is:
      cost(i, j) = |(rec_cum_dists[j - 1] - rec_cum_dists[i]) - ref_total_distance| +
                   penalty_weight * (
                       haversine_distance((recorded_points[i]['lat'], recorded_points[i]['lon']), ref_start_coord) +
                       haversine_distance((recorded_points[j-1]['lat'], recorded_points[j-1]['lon']), ref_end_coord)
                   )
    Returns candidate boundaries (i, j) with minimum cost.
    """
    best_i = initial_start
    best_j = initial_end
    candidate_distance = rec_cum_dists[initial_end - 1] - rec_cum_dists[initial_start]
    best_cost = abs(candidate_distance - ref_total_distance) + penalty_weight * (
        haversine_distance((recorded_points[initial_start]['lat'], recorded_points[initial_start]['lon']), ref_start_coord) +
        haversine_distance((recorded_points[initial_end-1]['lat'], recorded_points[initial_end-1]['lon']), ref_end_coord)
    )
    i_min, i_right = distance_window_bounds(rec_cum_dists, initial_start, iterative_window_start)
    end_left, end_right = distance_window_bounds(rec_cum_dists, initial_end - 1, iterative_window_end)
    i_max = min(len(recorded_points) - 2, i_right - 1)
    j_min = max(end_left + 1, i_min + 2)
    j_max = min(len(recorded_points), end_right)
    logging.debug("Iterative refinement: start in range [%d,%d], end in range [%d,%d].", i_min, i_max, j_min, j_max)
    start_distances = {i: haversine_distance(
        (recorded_points[i]['lat'], recorded_points[i]['lon']), ref_start_coord)
        for i in range(i_min, i_max + 1)}
    end_distances = {j: haversine_distance(
        (recorded_points[j-1]['lat'], recorded_points[j-1]['lon']), ref_end_coord)
        for j in range(j_min, j_max + 1)}
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            if j <= i + 1:
                continue
            seg_distance = rec_cum_dists[j - 1] - rec_cum_dists[i]
            cost = abs(seg_distance - ref_total_distance) + penalty_weight * (start_distances[i] + end_distances[j])
            if cost < best_cost:
                best_cost = cost
                best_i = i
                best_j = j
    logging.debug("Best match of iterative refinement: start %d, end %d, best cost %f.", best_i, best_j, best_cost)
    return best_i, best_j

def refine_boundaries_with_endpoint_anchoring(recorded_points: List[Dict[str, Any]],
                                              initial_start: int,
                                              initial_end: int,
                                              ref_points: List[Dict[str, Any]],
                                              rec_cum_dists: List[float],
                                              iterative_window_start: int,
                                              iterative_window_end: int,
                                              anchor_alpha: float,
                                              anchor_beta1: float,
                                              anchor_beta2: float,
                                              resample_count: int,
                                              shape_mode: str,
                                              lat_scale_ref: float) -> Tuple[int, int]:
    """
    Refine candidate boundaries using endpoint anchoring.
    
    The function computes the overall full cost (via DTW on the entire segment) and then performs
    a grid search (within specified windows) that adds:
      - a cost for the start subsegment (first L points) weighted by anchor_beta1,
      - a cost for the end subsegment (last L points) weighted by anchor_beta2,
      - a boundary penalty (Euclidean distances from candidate endpoints to reference endpoints) weighted by anchor_alpha.
    
    L is set to max(3, int(0.1 * resample_count)).
    Returns refined candidate boundaries (i, j).
    """
    ref_total_distance = compute_total_distance(ref_points)
    ref_resampled = resample_points(ref_points, resample_count)
    ref_shape = build_shape_sequence(ref_resampled, shape_mode, lat_scale_ref)
    candidate_full = recorded_points[initial_start:initial_end]
    candidate_full_resampled = resample_points(candidate_full, resample_count)
    candidate_full_shape = build_shape_sequence(candidate_full_resampled, shape_mode, lat_scale_ref)
    full_cost = fastdtw(candidate_full_shape, ref_shape, dist=_DTW_DISTANCE_FN)[0] / max(1, len(ref_shape))

    L = max(3, int(0.1 * resample_count))
    ref_start_sub = resample_points(ref_points[0:L], L)
    ref_end_sub = resample_points(ref_points[-L:], L)
    ref_start_shape = build_shape_sequence(ref_start_sub, shape_mode, lat_scale_ref)
    ref_end_shape = build_shape_sequence(ref_end_sub, shape_mode, lat_scale_ref)

    best_i = initial_start
    best_j = initial_end
    best_cost = full_cost + anchor_alpha * (
        haversine_distance((recorded_points[initial_start]['lat'], recorded_points[initial_start]['lon']),
                           (ref_points[0]['lat'], ref_points[0]['lon'])) +
        haversine_distance((recorded_points[initial_end-1]['lat'], recorded_points[initial_end-1]['lon']),
                           (ref_points[-1]['lat'], ref_points[-1]['lon']))
    )

    i_min = max(0, initial_start - iterative_window_start)
    i_max = min(len(recorded_points) - 2, initial_start + iterative_window_start)
    j_min = max(initial_end - iterative_window_end, i_min + 2)
    j_max = min(len(recorded_points), initial_end + iterative_window_end)
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
            if j <= i + 1:
                continue
            candidate_resampled = resample_points(recorded_points[i:j], resample_count)
            candidate_shape = build_shape_sequence(candidate_resampled, shape_mode, lat_scale_ref)
            full_cost_candidate = fastdtw(candidate_shape, ref_shape, dist=_DTW_DISTANCE_FN)[0] / max(1, len(ref_shape))
            candidate_start_sub = resample_points(recorded_points[i:i+L], L) if len(recorded_points[i:i+L]) >= L else None
            candidate_end_sub = resample_points(recorded_points[j-L:j], L) if len(recorded_points[j-L:j]) >= L else None
            if candidate_start_sub is None or candidate_end_sub is None:
                continue
            start_shape = build_shape_sequence(candidate_start_sub, shape_mode, lat_scale_ref)
            end_shape = build_shape_sequence(candidate_end_sub, shape_mode, lat_scale_ref)
            start_cost = fastdtw(start_shape, ref_start_shape, dist=_DTW_DISTANCE_FN)[0] / max(1, len(ref_start_shape))
            end_cost = fastdtw(end_shape, ref_end_shape, dist=_DTW_DISTANCE_FN)[0] / max(1, len(ref_end_shape))
            boundary_penalty = anchor_alpha * (
                haversine_distance((recorded_points[i]['lat'], recorded_points[i]['lon']),
                                   (ref_points[0]['lat'], ref_points[0]['lon'])) +
                haversine_distance((recorded_points[j-1]['lat'], recorded_points[j-1]['lon']),
                                   (ref_points[-1]['lat'], ref_points[-1]['lon']))
            )
            cost = full_cost_candidate + anchor_beta1 * start_cost + anchor_beta2 * end_cost + boundary_penalty
            if cost < best_cost:
                best_cost = cost
                best_i = i
                best_j = j
    return best_i, best_j

def shape_bounds_overlap(recorded_points, ref_points, lat_scale_ref, gps_error_m, ref_name):
    rh_margin = max(0.0, gps_error_m)
    ref_rhom = compute_rhomboid_extents(ref_points, lat_scale_ref, margin_m=rh_margin)
    rec_rhom = compute_rhomboid_extents(recorded_points, lat_scale_ref, margin_m=rh_margin)
    if ref_rhom and rec_rhom and not rhomboid_extents_overlap(ref_rhom, rec_rhom):
        if logging.getLogger().isEnabledFor(logging.INFO):
            logging.info("Skipping reference %s: no overlap with recorded track rhomboid bounds.", ref_name or "<ref>")
        return False
    return True


def shape_boundary_seeds(points, anchor, normal, bbox, half_line_m, lat_scale):
    """Find crossings that the endpoint sample box would otherwise miss."""
    return [event for event in find_line_crossings(
        points, anchor, normal, 0, len(points), lat_scale, half_line_m)
        if point_in_bbox(event, bbox)
        and not all(point_in_bbox(points[event[k]], bbox) for k in ("idx0", "idx1"))]


def coverage_stations(ref_points, lat_scale_ref, origin):
    length = compute_total_distance(ref_points)
    count = math.ceil(length / 8.) + 1
    if count < 2:
        return []
    coordinates = _points_to_xy(resample_points(ref_points, count), origin, lat_scale_ref)
    return [(i * length / (count - 1), xy) for i, xy in enumerate(coordinates)]


def format_coverage(report, radius):
    def meters(value):
        return "unavailable" if value is None else f"{value:.2f}"
    return (f"probe_radius_m={meters(radius)} required_radius_m={meters(report.required_radius_m)} "
            f"fits={report.fits} first_failed_m={meters(report.first_failed_m)} "
            f"longest_failed_m={meters(report.longest_failed_m)} "
            f"failed_start_m={meters(report.failed_start_m)} failed_end_m={meters(report.failed_end_m)}")


def coverage_radius(value):
    radius = float(value)
    if not math.isfinite(radius) or radius < 0:
        raise argparse.ArgumentTypeError("coverage radius must be finite and nonnegative")
    return radius


def score_shape_window(points, ref_shape, ref_distance_m, resample_count, shape_mode,
                       lat_scale_ref, distance_fn, dtw_window_m):
    """Measure whole-interval and worst local DTW using the existing path metric."""
    candidate = build_shape_sequence(resample_points(points, resample_count), shape_mode, lat_scale_ref)
    total, path = fastdtw(candidate, ref_shape, dist=distance_fn)
    average = total / max(1, len(ref_shape))
    if dtw_window_m <= 0 or not path:
        return average, None
    spacing = ref_distance_m / max(1, len(ref_shape) - 1)
    size = max(1, int(round(dtw_window_m / max(spacing, 1e-6))))
    costs = [distance_fn(candidate[i], ref_shape[j]) for i, j in path]
    size = min(size, len(costs))
    current = sum(costs[:size])
    maximum = current / size
    for i in range(size, len(costs)):
        current += costs[i] - costs[i - size]
        maximum = max(maximum, current / size)
    return average, maximum


def envelope_window_failure(distances, cumulative, radius, allowance, sample_max,
                            window_m, off_pct):
    """Return the envelope gate that rejects the supplied continuous interval."""
    allow_points, allow_m = allowance
    allow_m = max(1., allow_m)
    if radius <= 0:
        return None
    if window_m > 0:
        prefix = _prefix_counts([distance > radius for distance in distances])
        end = 0
        base = math.ceil(allow_points * window_m / allow_m)
        for start, distance in enumerate(cumulative):
            while end < len(cumulative) and cumulative[end] - distance <= window_m:
                end += 1
            if prefix[end] - prefix[start] > max(base, math.ceil(off_pct * (end - start))):
                return "strict envelope"
    guard = max(1, int(.05 * (len(distances) - 1)))
    stop = len(distances) - guard
    if stop - guard > 1:
        span = cumulative[stop - 1] - cumulative[guard]
        step = max(1, (stop - guard) // sample_max) if sample_max > 0 else 1
        if sum(d > radius for d in distances[guard:stop:step]) > math.ceil(allow_points * span / allow_m):
            return "global envelope"
    return None


def find_all_segment_matches(recorded_points: List[Dict[str, Any]],
                             ref_points: List[Dict[str, Any]],
                             candidate_margin: float,
                             dtw_threshold: float,
                             dtw_window_m: float,
                             dtw_window_max_avg: float,
                             resample_count: int,
                             shape_mode: str,
                             lat_scale_ref: float,
                             min_gap: int = 1,
                             bbox_margin_m: float = 30,
                             gps_error_m: float = 12.0,
                             candidate_endpoint_margin_m: float = -1.0,
                             envelope_max_m: float = -1.0,
                             envelope_allow_off: Tuple[int, float] = (2, 100.0),
                             envelope_sample_max: int = 200,
                             strict_envelope_window_m: float = -1.0,
                             strict_envelope_off_pct: float = 0.0,
                             prefilter_xtrack_p95_m: float = -1.0,
                             prefilter_xtrack_max_m: float = -1.0,
                             prefilter_xtrack_samples: int = 80,
                             dump_pattern: Optional[str] = None,
                             ref_name: Optional[str] = None,
                             rec_cum_dists: Optional[List[float]] = None, *, ref_index=None, sparse_events=None,
                             line_half_len=None, ranked_runs=None, crossing_cap_m=math.inf,
                             index_offset=0) -> List[Tuple[int, int, float, int, int]]:
    """
    Three-bbox candidate search with logging and pre-counting of DTW candidates.
    See docstring in patch description for details.
    """
    assert recorded_points, "Recorded track must contain points."
    assert ref_points, "Reference segment must contain points."
    assert candidate_margin > 0, "candidate_margin must be positive."
    assert resample_count >= 2, "resample_count must be at least 2."

    ref_total_distance = compute_total_distance(ref_points)
    ref_resampled = resample_points(ref_points, resample_count)
    ref_shape = build_shape_sequence(ref_resampled, shape_mode, lat_scale_ref)
    if ref_index is None and not shape_bounds_overlap(recorded_points, ref_points, lat_scale_ref, gps_error_m, ref_name):
        return []
    ref_origin = (ref_points[0]["lat"], ref_points[0]["lon"])
    ref_poly_xy = _points_to_xy([(p["lat"], p["lon"]) for p in ref_points], ref_origin, lat_scale_ref)
    envelope_max_m = gps_error_m if envelope_max_m < 0 else envelope_max_m
    candidate_endpoint_margin_m = gps_error_m if candidate_endpoint_margin_m < 0 else candidate_endpoint_margin_m

    # Build bboxes
    ref_bbox = compute_bounding_box(ref_points)
    overall_margin = max(bbox_margin_m * OVERALL_BBOX_FACTOR, gps_error_m)
    bbox_overall = expand_bounding_box(ref_bbox, margin_m=overall_margin)

    ref_start = {'lat': ref_points[0]['lat'], 'lon': ref_points[0]['lon']}
    ref_end   = {'lat': ref_points[-1]['lat'], 'lon': ref_points[-1]['lon']}
    bbox_start = expand_bounding_box((ref_start['lat'], ref_start['lat'], ref_start['lon'], ref_start['lon']), margin_m=candidate_endpoint_margin_m)
    bbox_end   = expand_bounding_box((ref_end['lat'],   ref_end['lat'],   ref_end['lon'],   ref_end['lon']),   margin_m=candidate_endpoint_margin_m)

    # Precompute cumulative distances and "outside overall bbox" prefix sum
    if rec_cum_dists is None or len(rec_cum_dists) != len(recorded_points):
        rec_cum_dists = [0.0]
        for i in range(1, len(recorded_points)):
            d = haversine_distance((recorded_points[i-1]['lat'], recorded_points[i-1]['lon']),
                                   (recorded_points[i]['lat'], recorded_points[i]['lon']))
            rec_cum_dists.append(rec_cum_dists[-1] + d)
    outside = [0] * len(recorded_points)
    for i in range(len(recorded_points)):
        if not point_in_bbox(recorded_points[i], bbox_overall):
            outside[i] = 1
    # prefix sum of "outside" to quickly check segments
    pref_out = [0] * (len(recorded_points) + 1)
    for i, v in enumerate(outside, start=1):
        pref_out[i] = pref_out[i-1] + v

    # Precompute distances to reference polyline once per segment.
    dist_all: List[float] = []
    pref_off_all: List[int] = [0] * (len(recorded_points) + 1)
    if envelope_max_m > 0 or prefilter_xtrack_p95_m > 0 or prefilter_xtrack_max_m > 0 or strict_envelope_window_m > 0:
        off_all: List[int] = []
        rec_xy = [
            _point_to_xy(pt["lat"], pt["lon"], ref_origin, lat_scale_ref)
            for pt in recorded_points
        ]
        index = ref_index or PolylineIndex(ref_poly_xy)
        for i, (px, py) in enumerate(rec_xy):
            dist = index.distance(px, py)
            dist_all.append(dist)
            off_all.append(1 if envelope_max_m > 0 and dist > envelope_max_m else 0)
            pref_off_all[i + 1] = pref_off_all[i] + off_all[-1]
    strict_max_bad_start: Optional[List[int]] = None
    strict_rejects_total = 0
    dtw_window_rejects_total = 0
    if strict_envelope_window_m > 0:
        if envelope_max_m <= 0:
            envelope_max_m = gps_error_m
        n_points = len(recorded_points)
        end_idx = [0] * n_points
        j = 0
        for i in range(n_points):
            if j < i:
                j = i
            while j < n_points and (rec_cum_dists[j] - rec_cum_dists[i]) <= strict_envelope_window_m:
                j += 1
            end_idx[i] = max(i, j - 1)
        starts_by_end: List[List[int]] = [[] for _ in range(n_points)]
        allow_pts, allow_m = envelope_allow_off
        allow_m = max(1.0, allow_m)
        allow_off_base = int(math.ceil(allow_pts * (strict_envelope_window_m / allow_m)))
        bad_windows = 0
        for i in range(n_points):
            e = end_idx[i]
            if e < i:
                continue
            window_pts = e - i + 1
            off_count = pref_off_all[e + 1] - pref_off_all[i]
            allowed_off = allow_off_base
            if strict_envelope_off_pct > 0:
                allowed_off = max(allowed_off, int(math.ceil(strict_envelope_off_pct * window_pts)))
            if off_count > allowed_off:
                starts_by_end[e].append(i)
                bad_windows += 1
        strict_max_bad_start = [-1] * n_points
        max_bad = -1
        for e in range(n_points):
            if starts_by_end[e]:
                max_bad = max(max_bad, max(starts_by_end[e]))
            strict_max_bad_start[e] = max_bad
        if logging.getLogger().isEnabledFor(logging.INFO):
            logging.info(
                "Envelope prefilter (strict window): window=%.1fm envelope=%.2fm allow_off_base=%d off_pct=%.3f bad_windows=%d",
                strict_envelope_window_m,
                envelope_max_m,
                allow_off_base,
                strict_envelope_off_pct,
                bad_windows,
            )

    # Phase 1: enumerate candidate (s,e) pairs
    n = len(recorded_points)
    import bisect as _bis

    start_inside = [point_in_bbox(recorded_points[i], bbox_start) for i in range(n)]
    end_inside = [point_in_bbox(recorded_points[i], bbox_end) for i in range(n)]
    start_events, finish_events = {}, {}
    start_distances = end_distances = rec_cum_dists
    if sparse_events is not None and len(ref_points) >= 2:
        for anchor, bbox, membership, events, key in (
            (ref_origin, bbox_start, start_inside, start_events, "idx0"),
            ((ref_end["lat"], ref_end["lon"]), bbox_end, end_inside, finish_events, "idx1"),
        ):
            normal, scale = shape_endpoint_normal(ref_points, key == "idx1")
            found = shape_boundary_seeds(recorded_points, anchor, normal, bbox, line_half_len, scale)
            direction = normal if key == "idx0" else (-normal[0], -normal[1])
            for event in prefer_forward_crossings(
                    recorded_points, found, anchor, direction, scale, require_forward=True):
                sample_index = event[key]
                edge = rec_cum_dists[event["idx1"]] - rec_cum_dists[event["idx0"]]
                bracket_offset = event["fraction"] if key == "idx0" else 1. - event["fraction"]
                # Keep the outer export bracket, but an in-box inner fix is
                # also a valid center for the capped crossing search.
                inner = event["idx1" if key == "idx0" else "idx0"]
                if point_in_bbox(recorded_points[inner], bbox):
                    bracket_offset = min(bracket_offset, 1. - bracket_offset)
                if edge * bracket_offset <= crossing_cap_m + 1e-6:
                    membership[sample_index] = True
                    events[sample_index] = event

        def event_distances(events):
            if not events:
                return rec_cum_dists
            distances = list(rec_cum_dists)
            for index, event in events.items():
                lo, hi = event["idx0"], event["idx1"]
                distances[index] = rec_cum_dists[lo] + event["fraction"] * (
                    rec_cum_dists[hi] - rec_cum_dists[lo])
            return distances

        start_distances = event_distances(start_events)
        end_distances = event_distances(finish_events)
    # Log contiguous runs of start_inside == True
    runs = []
    run_s = None
    for i, flag in enumerate(start_inside + [False]):  # sentinel to flush
        if i in start_events:
            if run_s is not None:
                runs.append((run_s, i - 1))
                run_s = None
            runs.append((i, i))
        elif flag and run_s is None:
            run_s = i
        elif not flag and run_s is not None:
            runs.append((run_s, i-1))
            run_s = None

    if logging.getLogger().isEnabledFor(logging.INFO):
        if runs:
            logging.info("Start-bbox runs (inclusive indices): %s", ", ".join(f"[{a},{b}]" for a,b in runs))
        else:
            logging.info("No points in recorded track lie within start-bbox; skipping.")

    candidates: List[Tuple[int,int]] = []
    runs_and_candidates: List[Tuple[int, Tuple[int,int], List[Tuple[int,int]]]] = []
    # For each start index s inside start-bbox, compute e-range by distance window and filter
    for (rs, re) in runs:
        run_candidates_before_filter = 0
        accepted_in_run = 0
        strict_rejects_run = 0
        # We will log the union of [e_lo, e_hi) ranges for the run
        e_ranges = []
        s = rs
        run_cands: List[Tuple[int,int]] = []
        while s <= re:
            if not start_inside[s]:
                s += 1
                continue
            lower = start_distances[s] + ref_total_distance * (1 - candidate_margin)
            upper = start_distances[s] + ref_total_distance * (1 + candidate_margin)
            e_lo = _bis.bisect_left(end_distances, lower, lo=s+1, hi=n)
            e_hi = _bis.bisect_right(end_distances, upper, lo=s+1, hi=n)
            if e_lo < e_hi:
                e_ranges.append((e_lo, e_hi))
            run_candidates_before_filter += max(0, e_hi - e_lo)

            for e in range(e_lo, e_hi):
                # end must be in end-bbox
                if not end_inside[e]:
                    continue
                # All points between s..e must lie within overall bbox
                if s in start_events or e in finish_events:
                    begin, finish = start_events.get(s), finish_events.get(e)
                    interval = shape_interval(recorded_points, rec_cum_dists, s, e + 1, begin, finish)
                    if interval is None:
                        continue
                    clipped = shape_interval_points(recorded_points, interval)
                    if any(not point_in_bbox(point, bbox_overall) for point in clipped):
                        continue
                    if prefilter_xtrack_p95_m > 0 or prefilter_xtrack_max_m > 0:
                        guard = max(1, int(.05 * (len(clipped) - 1)))
                        stop = len(clipped) - guard
                        if stop - guard > 1:
                            p95, xmax = compute_xtrack_stats(
                                clipped, ref_points, lat_scale_ref, guard, stop,
                                sample_max=max(1, prefilter_xtrack_samples), ref_index=index)
                            if ((prefilter_xtrack_p95_m > 0 and p95 > prefilter_xtrack_p95_m)
                                    or (prefilter_xtrack_max_m > 0 and xmax > prefilter_xtrack_max_m)):
                                continue
                    sparse_events[s, e + 1] = (begin, finish)
                    candidates.append((s, e))
                    run_cands.append((s, e))
                    accepted_in_run += 1
                    continue
                outside_cnt = pref_out[e+1] - pref_out[s]
                if outside_cnt != 0:
                    continue
                if e <= s:
                    continue
                if envelope_max_m > 0 or prefilter_xtrack_p95_m > 0 or prefilter_xtrack_max_m > 0:
                    edge_guard = max(1, int(0.05 * (e - s)))
                    inner_s = s + edge_guard
                    inner_e = e - edge_guard
                    if inner_e > inner_s:
                        inner_len_m = rec_cum_dists[inner_e] - rec_cum_dists[inner_s]
                        if envelope_max_m > 0:
                            allow_pts, allow_m = envelope_allow_off
                            allow_m = max(1.0, allow_m)
                            allowed_off = int(math.ceil(allow_pts * (inner_len_m / allow_m)))
                            if envelope_sample_max > 0 and (inner_e - inner_s + 1) > envelope_sample_max:
                                step = max(1, (inner_e - inner_s + 1) // envelope_sample_max)
                                off_count = 0
                                for idx in range(inner_s, inner_e + 1, step):
                                    if dist_all[idx] > envelope_max_m:
                                        off_count += 1
                                if off_count > allowed_off:
                                    continue
                            else:
                                off_count = pref_off_all[inner_e + 1] - pref_off_all[inner_s]
                                if off_count > allowed_off:
                                    continue
                        if dist_all and (prefilter_xtrack_p95_m > 0 or prefilter_xtrack_max_m > 0):
                            sample_len = max(1, prefilter_xtrack_samples)
                            step = max(1, (inner_e - inner_s + 1) // sample_len)
                            sampled = dist_all[inner_s:inner_e + 1:step]
                            sampled.sort()
                            if prefilter_xtrack_p95_m > 0:
                                p95_idx = int(math.ceil(0.95 * len(sampled))) - 1
                                p95 = sampled[max(0, min(p95_idx, len(sampled) - 1))]
                                if p95 > prefilter_xtrack_p95_m:
                                    continue
                            if prefilter_xtrack_max_m > 0 and sampled[-1] > prefilter_xtrack_max_m:
                                continue
                if strict_max_bad_start is not None and strict_max_bad_start[e] >= s:
                    strict_rejects_total += 1
                    strict_rejects_run += 1
                    continue
                candidates.append((s, e))
                run_cands.append((s, e))
                accepted_in_run += 1
            s += 1

        if accepted_in_run > 0:
            runs_and_candidates.append((len(runs_and_candidates), (rs, re), run_cands))

        if logging.getLogger().isEnabledFor(logging.INFO):
            if e_ranges:
                # merge overlapping e_ranges for clearer logging
                e_ranges.sort()
                merged = []
                for a,b in e_ranges:
                    if not merged or a > merged[-1][1]:
                        merged.append([a,b])
                    else:
                        merged[-1][1] = max(merged[-1][1], b)
                e_ranges_str = ", ".join(f"[{a},{b})" for a,b in merged)
                logging.info("For start-run [%d,%d], end-index windows by distance: %s", rs, re, e_ranges_str)
            logging.info("Run [%d,%d]: %d distance-window pairs pre-filter; %d candidates after bbox filters.",
                         rs, re, run_candidates_before_filter, accepted_in_run)
            if strict_envelope_window_m > 0:
                logging.info("Run [%d,%d]: strict envelope rejects: %d", rs, re, strict_rejects_run)
            if accepted_in_run == 0:
                logging.info("Run [%d,%d] produced no valid end candidates; discarding this start-bbox excursion.", rs, re)

    if dump_pattern and runs_and_candidates and ref_name:
        try:
            export_candidate_runs_to_gpx(recorded_points, runs_and_candidates, ref_name, dump_pattern, index_offset)
        except Exception as ex:
            logging.warning("Failed to dump candidate runs to GPX: %s", ex)
    total_candidates = len(candidates)
    if logging.getLogger().isEnabledFor(logging.INFO):
        logging.info("Total DTW candidates to assess: %d", total_candidates)
        if strict_envelope_window_m > 0:
            logging.info("Strict envelope rejects total: %d", strict_rejects_total)
        if dtw_window_m > 0 and dtw_window_max_avg > 0:
            logging.info("DTW window rejects total: %d", dtw_window_rejects_total)

    # Early exit
    if total_candidates == 0:
        return []

    # Phase 2: compute DTW best per run (not global), then return list of per-run winners.
    matches: List[Tuple[int, int, float, int, int]] = []
    for run_idx, (rs, re), run_cands in runs_and_candidates:
        best = None  # (avg_cost, s, e, max_avg)
        ranked = []
        dtw_window_rejects_run = 0
        for s, e in run_cands:
            cand_pts = recorded_points[s:e+1]
            if sparse_events and (s, e + 1) in sparse_events:
                interval = shape_interval(recorded_points, rec_cum_dists, s, e + 1, *sparse_events[s, e + 1])
                cand_pts = shape_interval_points(recorded_points, interval)
            if len(cand_pts) < 2:
                continue
            avg_cost, max_avg = score_shape_window(
                cand_pts, ref_shape, ref_total_distance, resample_count, shape_mode,
                lat_scale_ref, _DTW_DISTANCE_FN,
                dtw_window_m if dtw_window_max_avg > 0 else 0.)
            if max_avg is not None and max_avg > dtw_window_max_avg:
                dtw_window_rejects_run += 1
                dtw_window_rejects_total += 1
                continue
            logging.debug("DTW for run=%d s=%d e=%d: total %f, avg %f.", run_idx, s, e, avg_cost * max(1, len(ref_shape)), avg_cost)
            if ranked_runs is not None and avg_cost < dtw_threshold:
                ranked.append((s, e + 1, avg_cost, s, e + 1))
            if best is None or avg_cost < best[0]:
                best = (avg_cost, s, e, max_avg)
        if best is not None and best[0] < dtw_threshold:
            avg_cost, s_idx, e_idx, max_avg = best
            matches.append((s_idx, e_idx+1, avg_cost, s_idx, e_idx+1))
            if ranked_runs is not None:
                ranked_runs.append(sorted(ranked, key=lambda match: match[2]))
            if max_avg is not None:
                logging.info("Run %d winner: s=%d e=%d (exclusive), dtw_avg=%.2f, dtw_window_max_avg=%.2f", run_idx, s_idx, e_idx+1, avg_cost, max_avg)
            else:
                logging.info("Run %d winner: s=%d e=%d (exclusive), dtw_avg=%.2f", run_idx, s_idx, e_idx+1, avg_cost)
        else:
            logging.info("Run %d had no DTW winner under threshold (%.2f).", run_idx, dtw_threshold)
        if dtw_window_m > 0 and dtw_window_max_avg > 0 and dtw_window_rejects_run:
            logging.info("Run %d: DTW window rejects: %d", run_idx, dtw_window_rejects_run)
    return matches



def measure_segment_time(recorded_points: List[Dict[str, Any]],
                         start_idx: int,
                         end_idx: int) -> Optional[float]:
    """
    Compute the elapsed time (in seconds) between the first and last point of a segment.
    """
    if not (0 <= start_idx < end_idx <= len(recorded_points)):
        logging.warning("Invalid indices for time measurement: start=%s end=%s len(points)=%s", start_idx, end_idx, len(recorded_points))
        return None
    start_time = recorded_points[start_idx]['time']
    end_time = recorded_points[end_idx - 1]['time']
    if start_time and end_time:
        seconds = (end_time - start_time).total_seconds()
        logging.debug("Measured time for segment (%d, %d): %.2f seconds", start_idx, end_idx, seconds)
        return seconds
    logging.warning("Missing timestamp for segment endpoints %d and %d.", start_idx, end_idx)
    return None

def export_match_bundle(match: Dict[str, Any],
                        recorded_points: List[Dict[str, Any]],
                        ref_points: List[Dict[str, Any]],
                        recorded_filename: str,
                        ref_filename: str,
                        output_gpx: str,
                        bbox_margin: float,
                        match_num: int,
                        line_length_m: float,
                        start_line_points: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None,
                        finish_line_points: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None) -> None:
    """
    Export a single matched segment with reference, start/finish lines, and crossings.
    """
    gpx = gpxpy.gpx.GPX()
    start_idx = match["start_index"]
    end_idx = match["end_index"]

    def add_track(track_name: str, points: List[gpxpy.gpx.GPXTrackPoint]) -> None:
        track = gpxpy.gpx.GPXTrack()
        track.name = track_name
        segment = gpxpy.gpx.GPXTrackSegment()
        for pt in points:
            segment.points.append(pt)
        track.segments.append(segment)
        gpx.tracks.append(track)

    recorded_track_name = f"{os.path.basename(recorded_filename)} - {ref_filename} (match {match_num})"
    recorded_pts = [
        gpxpy.gpx.GPXTrackPoint(pt["lat"], pt["lon"], time=pt.get("time"))
        for pt in recorded_points[start_idx:end_idx]
    ]
    add_track(recorded_track_name, recorded_pts)

    if ref_points:
        ref_track_name = f"reference: {ref_filename}"
        ref_pts = [
            gpxpy.gpx.GPXTrackPoint(pt["lat"], pt["lon"], time=pt.get("time"))
            for pt in ref_points
        ]
        add_track(ref_track_name, ref_pts)

    if start_line_points and finish_line_points:
        add_track(
            f"start line: {ref_filename}",
            [gpxpy.gpx.GPXTrackPoint(start_line_points[0]["lat"], start_line_points[0]["lon"]),
             gpxpy.gpx.GPXTrackPoint(start_line_points[1]["lat"], start_line_points[1]["lon"])],
        )
        add_track(
            f"finish line: {ref_filename}",
            [gpxpy.gpx.GPXTrackPoint(finish_line_points[0]["lat"], finish_line_points[0]["lon"]),
             gpxpy.gpx.GPXTrackPoint(finish_line_points[1]["lat"], finish_line_points[1]["lon"])],
        )
    elif len(ref_points) >= 2:
        start_coords = (ref_points[0]["lat"], ref_points[0]["lon"])
        end_coords = (ref_points[-1]["lat"], ref_points[-1]["lon"])
        start_normal, _ = shape_endpoint_normal(ref_points, False)
        end_normal, _ = shape_endpoint_normal(ref_points, True)
        line_len = max(0.1, float(line_length_m))

        def line_points(anchor: Tuple[float, float], normal: Tuple[float, float]) -> List[gpxpy.gpx.GPXTrackPoint]:
            tangent = (-normal[1], normal[0])
            half = line_len / 2.0
            east = tangent[0] * half
            north = tangent[1] * half
            p1 = offset_latlon(anchor[0], anchor[1], north, east)
            p2 = offset_latlon(anchor[0], anchor[1], -north, -east)
            return [
                gpxpy.gpx.GPXTrackPoint(p1[0], p1[1]),
                gpxpy.gpx.GPXTrackPoint(p2[0], p2[1]),
            ]

        add_track(f"start line: {ref_filename}", line_points(start_coords, start_normal))
        add_track(f"finish line: {ref_filename}", line_points(end_coords, end_normal))

    def add_crossing_track(name: str, crossing: Optional[Dict[str, Any]]) -> None:
        if not crossing:
            return
        if crossing.get('trap_midpoint'):
            # The virtual coordinate is the entry/exit chord midpoint, not an
            # interpolation between its original temporal bracketing samples.
            points = []
            for label, event in (('trap entry',crossing['entry']),
                                 ('trap midpoint',crossing),('trap exit',crossing['exit'])):
                point = gpxpy.gpx.GPXTrackPoint(event['lat'],event['lon'],time=event.get('time'))
                point.description = f'{name} {label}'
                points.append(point)
            add_track(name,points)
            add_crossing_track(name+' trap entry',crossing['entry'])
            add_crossing_track(name+' trap exit',crossing['exit'])
            return
        points: List[gpxpy.gpx.GPXTrackPoint] = []
        interp = crossing.get("interp", False)
        idx0 = crossing.get("idx0")
        idx1 = crossing.get("idx1")
        if interp and idx0 is not None and idx1 is not None and 0 <= idx0 < len(recorded_points) and 0 <= idx1 < len(recorded_points):
            before = recorded_points[idx0]
            after = recorded_points[idx1]
            before_pt = gpxpy.gpx.GPXTrackPoint(before["lat"], before["lon"], time=before.get("time"))
            before_pt.description = f"{name} bracket start"
            points.append(before_pt)
            interp_pt = gpxpy.gpx.GPXTrackPoint(crossing["lat"], crossing["lon"], time=crossing.get("time"))
            interp_pt.description = f"{name} interpolated"
            points.append(interp_pt)
            after_pt = gpxpy.gpx.GPXTrackPoint(after["lat"], after["lon"], time=after.get("time"))
            after_pt.description = f"{name} bracket end"
            points.append(after_pt)
        else:
            single = gpxpy.gpx.GPXTrackPoint(crossing["lat"], crossing["lon"], time=crossing.get("time"))
            single.description = name
            points.append(single)
        add_track(name, points)

    add_crossing_track("start crossing", match.get("start_crossing"))
    add_crossing_track("finish crossing", match.get("end_crossing"))

    with open(output_gpx, "w", encoding="utf-8") as f:
        f.write(gpx.to_xml())
    logging.info("Exported matched segments to GPX file: %s", output_gpx)

def export_unmatched_segments(recorded_points: List[Dict[str, Any]],
                              unmatched_windows: List[Tuple[int, int]],
                              recorded_filename: str,
                              output_gpx: str,
                              rec_cum_dists: Optional[List[float]] = None,
                              min_length_m: float = -1.0,
                              max_length_m: float = -1.0) -> None:
    """
    Export unmatched recorded windows as a single GPX with multiple tracks.
    """
    gpx = gpxpy.gpx.GPX()

    for idx, (start_idx, end_idx) in enumerate(unmatched_windows, start=1):
        if end_idx - start_idx < 2:
            continue
        if rec_cum_dists is not None and len(rec_cum_dists) == len(recorded_points):
            seg_len = rec_cum_dists[end_idx - 1] - rec_cum_dists[start_idx]
            if min_length_m > 0 and seg_len < min_length_m:
                continue
            if max_length_m > 0 and seg_len > max_length_m:
                continue
        track = gpxpy.gpx.GPXTrack()
        track.name = f"unmatched {idx}: {os.path.basename(recorded_filename)} [{start_idx},{end_idx})"
        segment = gpxpy.gpx.GPXTrackSegment()
        for pt in recorded_points[start_idx:end_idx]:
            segment.points.append(gpxpy.gpx.GPXTrackPoint(pt["lat"], pt["lon"], time=pt.get("time")))
        track.segments.append(segment)
        gpx.tracks.append(track)

    with open(output_gpx, "w", encoding="utf-8") as f:
        f.write(gpx.to_xml())
    logging.info("Exported unmatched segments to GPX file: %s", output_gpx)

def format_elapsed_seconds(seconds: float) -> str:
    """Round to milliseconds, keeping two decimal places for exact hundredths."""
    return f"{seconds:.3f}".removesuffix("0")

def output_results(results: List[Dict[str, Any]],
                   output_mode: str,
                   output_file: Optional[str],
                   detailed_stdout: bool = False) -> None:
    """
    Output results in stdout, csv, or xlsx.
    
    The output columns include:
      - "Ref Start": reference segment start coordinates.
      - "Ref End": reference segment end coordinates.
      - "Start Diff (m)": difference between detected and reference start.
      - "End Diff (m)": difference between detected and reference end.
      - "Ref Dist (m)": total distance of the reference segment.
      - "Detected Dist (m)": total distance of the detected segment.
    """
    header = ["Match", "Segment", "Start Idx", "End Idx", "Start Cross 0", "Start Cross 1",
              "End Cross 0", "End Cross 1", "Start Interp", "End Interp",
              "Ref Dist (m)", "Detected Dist (m)",
              "DTW Avg (m)", "Time (s)", "Time (H:M:S)",
              "Ref Start", "Ref End", "Start Diff (m)", "End Diff (m)"]
    if output_mode == "stdout" and not detailed_stdout:
        compact_header = ["Match", "Segment", "Ref Dist (m)", "Detected Dist (m)", "Time (s)", "Time (H:M:S)"]
        print("{:<8} {:<35} {:>15} {:>20} {:>12} {:>15}".format(*compact_header))
        print("-" * 112)
        for res in results:
            time_seconds = res["time_seconds"] if res["time_seconds"] is not None else -1
            print("{:<8} {:<35} {:>15.2f} {:>20.2f} {:>12} {:>15}".format(
                f"match{res['match_num']}",
                res["segment"],
                res["ref_distance"],
                res["detected_distance"],
                format_elapsed_seconds(time_seconds),
                res["time_str"] if res["time_str"] is not None else "N/A",
            ))
    elif output_mode == "stdout":
        print("{:<8} {:<25} {:>10} {:>10} {:>12} {:>12} {:>12} {:>12} {:>12} {:>10} {:>15} {:>20} {:>15} {:>12} {:>15} {:>25} {:>25} {:>18} {:>15}".format(*header))
        print("-" * 240)
        for res in results:
            print("{:<8} {:<25} {:>10} {:>10} {:>12} {:>12} {:>12} {:>12} {:>12} {:>10} {:>15.2f} {:>20.2f} {:>15.2f} {:>12} {:>15} {:>25} {:>25} {:>18.2f} {:>15.2f}".format(
                f"match{res['match_num']}",
                res["segment"],
                res["start_index"],
                res["end_index"],
                res["start_cross_idx0"] if res["start_cross_idx0"] is not None else -1,
                res["start_cross_idx1"] if res["start_cross_idx1"] is not None else -1,
                res["end_cross_idx0"] if res["end_cross_idx0"] is not None else -1,
                res["end_cross_idx1"] if res["end_cross_idx1"] is not None else -1,
                "Y" if res["start_cross_interp"] else "N",
                "Y" if res["end_cross_interp"] else "N",
                res["ref_distance"],
                res["detected_distance"],
                res["dtw_avg"],
                format_elapsed_seconds(res["time_seconds"] if res["time_seconds"] is not None else -1),
                res["time_str"] if res["time_str"] is not None else "N/A",
                res["ref_start"],
                res["ref_end"],
                res["start_diff"],
                res["end_diff"]
            ))
    elif output_mode == "csv":
        if output_file is None:
            raise ValueError("Output file must be provided for CSV output.")
        with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(header)
            for res in results:
                writer.writerow([
                    f"match{res['match_num']}",
                    res["segment"],
                    res["start_index"],
                    res["end_index"],
                    res["start_cross_idx0"] if res["start_cross_idx0"] is not None else "",
                    res["start_cross_idx1"] if res["start_cross_idx1"] is not None else "",
                    res["end_cross_idx0"] if res["end_cross_idx0"] is not None else "",
                    res["end_cross_idx1"] if res["end_cross_idx1"] is not None else "",
                    "Y" if res["start_cross_interp"] else "N",
                    "Y" if res["end_cross_interp"] else "N",
                    f"{res['ref_distance']:.2f}",
                    f"{res['detected_distance']:.2f}",
                    f"{res['dtw_avg']:.2f}",
                    format_elapsed_seconds(res["time_seconds"]) if res["time_seconds"] is not None else "",
                    res["time_str"] if res["time_str"] is not None else "",
                    res["ref_start"],
                    res["ref_end"],
                    f"{res['start_diff']:.2f}",
                    f"{res['end_diff']:.2f}"
                ])
        logging.info("Results written to CSV file: %s", output_file)
    elif output_mode == "xlsx":
        if output_file is None:
            raise ValueError("Output file must be provided for XLSX output.")
        if Workbook is None:
            raise ImportError("openpyxl is required for XLSX output.")
        wb = Workbook()
        ws = wb.active
        ws.title = "Segment Times"
        ws.append(header)
        for res in results:
            ws.append([
                f"match{res['match_num']}",
                res["segment"],
                res["start_index"],
                res["end_index"],
                res["start_cross_idx0"] if res["start_cross_idx0"] is not None else None,
                res["start_cross_idx1"] if res["start_cross_idx1"] is not None else None,
                res["end_cross_idx0"] if res["end_cross_idx0"] is not None else None,
                res["end_cross_idx1"] if res["end_cross_idx1"] is not None else None,
                "Y" if res["start_cross_interp"] else "N",
                "Y" if res["end_cross_interp"] else "N",
                float(f"{res['ref_distance']:.2f}"),
                float(f"{res['detected_distance']:.2f}"),
                float(f"{res['dtw_avg']:.2f}"),
                float(format_elapsed_seconds(res["time_seconds"])) if res["time_seconds"] is not None else None,
                res["time_str"] if res["time_str"] is not None else "",
                res["ref_start"],
                res["ref_end"],
                float(f"{res['start_diff']:.2f}"),
                float(f"{res['end_diff']:.2f}")
            ])
        wb.save(output_file)
        logging.info("Results written to XLSX file: %s", output_file)
    else:
        raise ValueError(f"Unsupported output mode: {output_mode}")

# -------------------------------------
# Main Routine
# -------------------------------------

def match_shape_part(recorded_points, rec_cum_dists, full_recording, offset,
                     part_number, multipart, ref_points, seg_filename, args, get_ref_index,
                     results, all_accepted_windows):
    shape_mode = "step_vectors" if args.shape_mode == "auto" else args.shape_mode
    lat_scale_ref = sum(p["lat"] for p in ref_points) / len(ref_points)

    ref_start_coords = (ref_points[0]['lat'], ref_points[0]['lon'])
    ref_end_coords = (ref_points[-1]['lat'], ref_points[-1]['lon'])
    ref_distance = compute_total_distance(ref_points)
    logging.info("Reference '%s' start: (%.6f, %.6f), end: (%.6f, %.6f), distance: %.2f m",
                 seg_filename, ref_start_coords[0], ref_start_coords[1],
                 ref_end_coords[0], ref_end_coords[1], ref_distance)
    resample_count = args.resample_count
    if args.target_spacing_m > 0:
        resample_count = compute_resample_count(ref_points, args.target_spacing_m, args.resample_max)

    if not shape_bounds_overlap(recorded_points, ref_points, lat_scale_ref, args.gps_error_m, seg_filename):
        logging.info("No matching segments found for reference '%s'.", seg_filename)
        return
    ref_index = get_ref_index()
    sparse_events = {}
    ranked_runs = []
    matches = find_all_segment_matches(
        recorded_points,
        ref_points,
        candidate_margin=args.candidate_margin,
        dtw_threshold=args.dtw_threshold,
        dtw_window_m=args.dtw_window_m,
        dtw_window_max_avg=args.dtw_window_max_avg,
        resample_count=resample_count,
        shape_mode=shape_mode,
        lat_scale_ref=lat_scale_ref,
        min_gap=args.min_gap,
        bbox_margin_m=args.bbox_margin,
        gps_error_m=args.gps_error_m,
        candidate_endpoint_margin_m=args.candidate_endpoint_margin_m,
        envelope_max_m=args.envelope_max_m,
        envelope_allow_off=(int(args.envelope_allow_off[0]), float(args.envelope_allow_off[1])),
        envelope_sample_max=args.envelope_sample_max,
        strict_envelope_window_m=args.strict_envelope_window_m,
        strict_envelope_off_pct=args.strict_envelope_off_pct,
        prefilter_xtrack_p95_m=args.prefilter_xtrack_p95_m,
        prefilter_xtrack_max_m=args.prefilter_xtrack_max_m,
        prefilter_xtrack_samples=args.prefilter_xtrack_samples,
        dump_pattern=args.dump_candidates_gpx,
        ref_name=seg_filename if not multipart else f"{seg_filename}.part{part_number}",
        rec_cum_dists=rec_cum_dists,
        ref_index=ref_index,
        sparse_events=sparse_events,
        ranked_runs=ranked_runs,
        crossing_cap_m=args.crossing_window_max,
        index_offset=offset,
        line_half_len=args.line_length_m / 2 if args.line_length_m > 0 else None,
    )
    if not matches:
        logging.info("No matching segments found for reference '%s'.", seg_filename)
        return

    reference_cumulative = [0.0]
    for previous, point in zip(ref_points, ref_points[1:]):
        reference_cumulative.append(reference_cumulative[-1] + haversine_distance(
            (previous['lat'], previous['lon']), (point['lat'], point['lon'])))
    reference_sampler = make_distance_sampler(ref_points, reference_cumulative)
    recorded_distance_sampler = make_distance_sampler(recorded_points, rec_cum_dists)
    L = max(3, int(0.1 * resample_count))
    endpoint_context_m = 0.1 * ref_distance
    ref_start_sub, _ = reference_sampler(0., endpoint_context_m, L)
    ref_end_sub, _ = reference_sampler(ref_distance - endpoint_context_m, ref_distance, L)
    crossing_L = max(args.crossing_shape_window_min, int(args.crossing_shape_window_frac * resample_count))
    crossing_context_m = min(ref_distance, args.crossing_shape_window_frac * ref_distance)
    ref_start_sub_cross, _ = reference_sampler(0., crossing_context_m, crossing_L)
    ref_end_sub_cross, _ = reference_sampler(ref_distance - crossing_context_m, ref_distance, crossing_L)
    ref_start_shape_cross = build_shape_sequence(ref_start_sub_cross, shape_mode, lat_scale_ref)
    ref_end_shape_cross = build_shape_sequence(ref_end_sub_cross, shape_mode, lat_scale_ref)

    accepted_windows: List[Tuple[float, float]] = []
    if args.verbose:
        seg_cfg = argparse.Namespace(
            ref_segment=seg_filename,
            resample_count=resample_count,
            crossing_L=crossing_L,
            crossing_edge_window_s=args.crossing_edge_window_s,
            line_length_m=args.line_length_m,
            bbox_margin=args.bbox_margin,
            candidate_margin=args.candidate_margin,
            crossing_window_max_m=args.crossing_window_max,
        )
        log_config(seg_cfg, "Segment")
    enforce_passage = args.single_passage and single_passage_eligible(
        ref_points, args.passage_radius, args.passage_edge_frac)
    if args.single_passage and not enforce_passage:
        logging.info("Single-passage check skipped for '%s': reference requires multiple or overlapping visits.", seg_filename)
    ref_shape = build_shape_sequence(resample_points(ref_points, resample_count), shape_mode, lat_scale_ref)
    envelope_radius = args.envelope_max_m if args.envelope_max_m >= 0 else args.gps_error_m
    if args.strict_envelope_window_m > 0 and envelope_radius <= 0:
        envelope_radius = args.gps_error_m
    coverage = (coverage_stations(ref_points, lat_scale_ref, ref_start_coords)
                if args.report_ordered_coverage_m is not None else None)
    attempted = {}
    for run in ranked_runs:
        for start_idx, end_idx, dtw_avg, orig_start, orig_end in run:
            if args.no_refinement:
                logging.info("Skipping refinement for [%d,%d).", orig_start, orig_end)
                final_start, final_end = start_idx, end_idx
            else:
                grid_start, grid_end = refine_boundaries_iteratively(
                        recorded_points, start_idx, end_idx,
                        ref_start_coords, ref_end_coords, ref_distance, rec_cum_dists,
                        iterative_window_start=args.iterative_window_start,
                        iterative_window_end=args.iterative_window_end,
                        penalty_weight=args.penalty_weight)
                spatial_weight = args.endpoint_spatial_weight
                final_start = refine_endpoint_boundary(
                    recorded_points, grid_start, ref_start_sub, L, args.endpoint_window_start, True,
                    shape_mode, lat_scale_ref, ref_start_coords, spatial_weight, rec_cum_dists, recorded_distance_sampler, endpoint_context_m)
                final_end = refine_endpoint_boundary(
                    recorded_points, grid_end - 1, ref_end_sub, L, args.endpoint_window_end, False,
                    shape_mode, lat_scale_ref, ref_end_coords, spatial_weight, rec_cum_dists, recorded_distance_sampler, endpoint_context_m) + 1
                # Fallback if refinement breaks monotonicity/length
                if final_end <= final_start:
                    logging.warning("Refinement produced end<=start for '%s'; falling back to original candidate [%d,%d).", seg_filename, orig_start, orig_end)
                    final_start, final_end = orig_start, orig_end

            def compute_crossings_and_diffs(start_idx: int, end_idx: int) -> Tuple[Tuple[float, float], Tuple[float, float], float, float, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
                def capped_crossings(points, anchor, normal, left, right, scale, half_len, center):
                    return find_line_crossings_in_distance_window(
                        points, rec_cum_dists, anchor, normal, center,
                        args.crossing_window_max, scale, half_len, left, right + 1)

                def capped_crossing(points, anchor, normal, left, right, scale, pick_last, half_len, center):
                    crossings = capped_crossings(points, anchor, normal, left, right, scale, half_len, center)
                    return (crossings[-1] if pick_last else crossings[0]) if crossings else None

                start_cross = None
                end_cross = None
                start_crossings: List[Dict[str, Any]] = []
                end_crossings: List[Dict[str, Any]] = []
                crossing_shape_weight = args.crossing_shape_weight
                line_half_len = max(0.0, args.line_length_m / 2.0) if args.line_length_m > 0 else None
                pair_resample = max(3, int(0.6 * resample_count))
                pair_resample = min(pair_resample, resample_count)
                ref_pair_resampled = resample_points(ref_points, pair_resample)
                ref_pair_shape = build_shape_sequence(ref_pair_resampled, shape_mode, lat_scale_ref)
                pair_shape_cache: Dict[Tuple[float, float], float] = {}
                def local_shape_cost(crossing: Dict[str, Any], is_start: bool) -> float:
                    idx0 = crossing.get("idx0")
                    idx1 = crossing.get("idx1")
                    if idx0 is None or idx1 is None:
                        return float("inf")
                    point = recorded_points[idx0]
                    position_m = rec_cum_dists[idx0] + haversine_distance(
                        (point['lat'], point['lon']), (crossing['lat'], crossing['lon']))
                    if is_start:
                        lo, hi = position_m, position_m + crossing_context_m
                        ref_shape = ref_start_shape_cross
                    else:
                        lo, hi = position_m - crossing_context_m, position_m
                        ref_shape = ref_end_shape_cross
                    if lo < -1e-6 or hi > rec_cum_dists[len(recorded_points)-1] + 1e-6:
                        return float('inf')
                    candidate, _source_positions = recorded_distance_sampler(max(0.,lo), hi, crossing_L)
                    cand_shape = build_shape_sequence(candidate, shape_mode, lat_scale_ref)
                    if not cand_shape or not ref_shape:
                        return float("inf")
                    dtw_distance, _ = fastdtw(cand_shape, ref_shape, dist=_DTW_DISTANCE_FN)
                    return dtw_distance / max(1, len(ref_shape))
                def pair_shape_cost(interval: ShapeInterval) -> float:
                    key = interval.start_position, interval.finish_position
                    if key not in pair_shape_cache:
                        candidate = shape_interval_points(recorded_points, interval)
                        candidate_resampled = resample_points(candidate, pair_resample)
                        cand_shape = build_shape_sequence(candidate_resampled, shape_mode, lat_scale_ref)
                        dtw_distance, _ = fastdtw(cand_shape, ref_pair_shape, dist=_DTW_DISTANCE_FN)
                        pair_shape_cache[key] = dtw_distance / max(1, len(ref_pair_shape))
                    return pair_shape_cache[key]
                if len(ref_points) >= 2:
                    start_normal, start_lat_scale = shape_endpoint_normal(ref_points, False)
                    end_normal, end_lat_scale = shape_endpoint_normal(ref_points, True)
                    ratio_factor = max(1.0, (rec_cum_dists[end_idx - 1] - rec_cum_dists[start_idx]) / max(ref_distance, 1e-9))
                    ratio_radius_m = args.crossing_expand_k * ref_distance * ratio_factor if args.crossing_expand_mode == 'ratio' else 0.0
                    expanded_start_m = min(args.crossing_window_max, max(args.endpoint_window_start, ratio_radius_m))
                    expanded_end_m = min(args.crossing_window_max, max(args.endpoint_window_end, ratio_radius_m))
                    s_lo, e_lo = 0, 0
                    s_hi = e_hi = len(recorded_points) - 1
                    start_crossings = find_line_crossings_in_time_window(
                        recorded_points, rec_cum_dists, ref_start_coords, start_normal,
                        start_idx, args.crossing_window_max, start_lat_scale,
                        args.crossing_edge_window_s, line_half_len)
                    end_crossings = find_line_crossings_in_time_window(
                        recorded_points, rec_cum_dists, ref_end_coords, end_normal,
                        end_idx - 1, args.crossing_window_max, end_lat_scale,
                        args.crossing_edge_window_s, line_half_len)
                    if not start_crossings:
                        start_crossings = find_line_crossings_in_distance_window(
                            recorded_points, rec_cum_dists, ref_start_coords, start_normal,
                            start_idx, expanded_start_m, start_lat_scale, line_half_len)
                        logging.info("Expanded start crossing search for '%s': radius_m=%.1f mode=%s hard_cap_m=%.1f",
                                     seg_filename, expanded_start_m, args.crossing_expand_mode, args.crossing_window_max)
                    if not end_crossings:
                        end_crossings = find_line_crossings_in_distance_window(
                            recorded_points, rec_cum_dists, ref_end_coords, end_normal,
                            end_idx - 1, expanded_end_m, end_lat_scale, line_half_len)
                        logging.info("Expanded end crossing search for '%s': radius_m=%.1f mode=%s hard_cap_m=%.1f",
                                     seg_filename, expanded_end_m, args.crossing_expand_mode, args.crossing_window_max)
                    start_crossings = prefer_forward_crossings(
                        recorded_points, start_crossings, ref_start_coords, start_normal, start_lat_scale)
                    end_crossings = prefer_forward_crossings(
                        recorded_points, end_crossings, ref_end_coords,
                        (-end_normal[0], -end_normal[1]), end_lat_scale)
                    start_cross = start_crossings[0] if start_crossings else None
                    end_cross = end_crossings[-1] if end_crossings else None

                    def end_crossings_for_start(s_idx: int) -> List[Dict[str, Any]]:
                        extra = max(args.gps_error_m * 4.0, ref_distance * 0.02)
                        lower = rec_cum_dists[s_idx] + ref_distance * (1 - args.candidate_margin) - extra
                        upper = rec_cum_dists[s_idx] + ref_distance * (1 + args.candidate_margin) + extra
                        import bisect as _bis
                        e_lo = _bis.bisect_left(rec_cum_dists, lower, lo=s_idx + 1, hi=len(rec_cum_dists) - 1)
                        e_hi = _bis.bisect_right(rec_cum_dists, upper, lo=s_idx + 1, hi=len(rec_cum_dists) - 1)
                        return capped_crossings(recorded_points, ref_end_coords, end_normal, e_lo, e_hi, end_lat_scale, line_half_len, end_idx - 1)

                    def start_crossings_for_end(e_idx: int) -> List[Dict[str, Any]]:
                        extra = max(args.gps_error_m * 4.0, ref_distance * 0.02)
                        lower = rec_cum_dists[e_idx] - ref_distance * (1 + args.candidate_margin) - extra
                        upper = rec_cum_dists[e_idx] - ref_distance * (1 - args.candidate_margin) + extra
                        import bisect as _bis
                        s_lo2 = _bis.bisect_left(rec_cum_dists, lower, lo=0, hi=e_idx)
                        s_hi2 = _bis.bisect_right(rec_cum_dists, upper, lo=0, hi=e_idx)
                        return capped_crossings(recorded_points, ref_start_coords, start_normal, s_lo2, s_hi2, start_lat_scale, line_half_len, start_idx)

                    if start_crossings and (end_cross is None or (end_cross and haversine_distance((end_cross["lat"], end_cross["lon"]), ref_end_coords) > args.bbox_margin)):
                        extended_end: List[Dict[str, Any]] = []
                        for sc in start_crossings:
                            extended_end.extend(end_crossings_for_start(sc["idx1"]))
                        if extended_end:
                            end_crossings = extended_end

                    if end_crossings and (start_cross is None or (start_cross and haversine_distance((start_cross["lat"], start_cross["lon"]), ref_start_coords) > args.bbox_margin)):
                        extended_start: List[Dict[str, Any]] = []
                        for ec in end_crossings:
                            extended_start.extend(start_crossings_for_end(ec["idx0"]))
                        if extended_start:
                            start_crossings = extended_start

                    ambiguous = len(start_crossings) > 1 or len(end_crossings) > 1
                    reversed_pair = (start_cross is not None and end_cross is not None
                                     and event_position(end_cross) <= event_position(start_cross))
                    if ambiguous or reversed_pair or (start_cross is None or end_cross is None) or (
                        (start_cross is not None and haversine_distance((start_cross["lat"], start_cross["lon"]), ref_start_coords) > args.bbox_margin)
                        or (end_cross is not None and haversine_distance((end_cross["lat"], end_cross["lon"]), ref_end_coords) > args.bbox_margin)
                    ):
                        if args.crossing_length_weight >= 0:
                            length_weight = args.crossing_length_weight
                        else:
                            length_weight = max(0.05, min(0.5, args.gps_error_m / max(1.0, ref_distance) * 50.0))
                        endpoint_weight = args.crossing_endpoint_weight
                        start_shape_costs: Dict[Tuple[int, int], float] = {}
                        end_shape_costs: Dict[Tuple[int, int], float] = {}
                        for sc in start_crossings:
                            key = (sc["idx0"], sc["idx1"])
                            start_shape_costs[key] = local_shape_cost(sc, True)
                        for ec in end_crossings:
                            key = (ec["idx0"], ec["idx1"])
                            end_shape_costs[key] = local_shape_cost(ec, False)
                        best = None
                        best_in_bounds = None
                        import bisect as _bis
                        for sc in start_crossings:
                            s_idx = sc["idx1"]
                            lower = rec_cum_dists[s_idx] + ref_distance * (1 - args.candidate_margin)
                            upper = rec_cum_dists[s_idx] + ref_distance * (1 + args.candidate_margin)
                            e_lo = _bis.bisect_left(rec_cum_dists, lower, lo=s_idx + 1, hi=len(rec_cum_dists) - 1)
                            e_hi = _bis.bisect_right(rec_cum_dists, upper, lo=s_idx + 1, hi=len(rec_cum_dists) - 1)
                            for ec in end_crossings:
                                e_idx = ec["idx0"]
                                pair = shape_interval(
                                    recorded_points, rec_cum_dists, start_idx, end_idx, sc, ec)
                                if pair is None:
                                    continue
                                in_window = e_lo <= e_idx <= e_hi
                                seg_len = pair.finish_m - pair.start_m
                                length_err = abs(seg_len - ref_distance)
                                s_diff = haversine_distance((sc["lat"], sc["lon"]), ref_start_coords)
                                e_diff = haversine_distance((ec["lat"], ec["lon"]), ref_end_coords)
                                sc_key = (sc["idx0"], sc["idx1"])
                                ec_key = (ec["idx0"], ec["idx1"])
                                shape_cost = pair_shape_cost(pair)
                                shape_cost += start_shape_costs.get(sc_key, float("inf"))
                                shape_cost += 2.0 * end_shape_costs.get(ec_key, float("inf"))
                                score = crossing_shape_weight * shape_cost + endpoint_weight * (s_diff + e_diff) + length_weight * length_err
                                if not in_window:
                                    score += endpoint_weight * 5.0
                                if s_diff <= args.bbox_margin and e_diff <= args.bbox_margin:
                                    in_bounds_score = (
                                        score,
                                        abs(event_position(sc) - start_idx) + abs(event_position(ec) - (end_idx - 1)),
                                        event_position(sc), event_position(ec),
                                    )
                                    if best_in_bounds is None or in_bounds_score < best_in_bounds[0]:
                                        best_in_bounds = (in_bounds_score, sc, ec)
                                if best is None or score < best[0]:
                                    best = (score, sc, ec)
                        if best_in_bounds is not None:
                            start_cross, end_cross = best_in_bounds[1], best_in_bounds[2]
                        elif best is not None:
                            start_cross, end_cross = best[1], best[2]
                            # If endpoint proximity still exceeds threshold, try snapping to best end/start crossing.
                            s_idx = start_cross["idx1"]
                            e_idx = end_cross["idx0"]
                            if event_position(end_cross) <= event_position(start_cross):
                                start_cross = None
                                end_cross = None
                            if start_cross and end_cross:
                                s_diff = haversine_distance((start_cross["lat"], start_cross["lon"]), ref_start_coords)
                                e_diff = haversine_distance((end_cross["lat"], end_cross["lon"]), ref_end_coords)
                                if e_diff > args.bbox_margin:
                                    best_end = None
                                    for ec in end_crossings:
                                        e_idx = ec["idx0"]
                                        if e_idx <= s_idx:
                                            continue
                                        seg_len = rec_cum_dists[e_idx] - rec_cum_dists[s_idx]
                                        length_err = abs(seg_len - ref_distance)
                                        e_diff = haversine_distance((ec["lat"], ec["lon"]), ref_end_coords)
                                        score = endpoint_weight * e_diff + length_weight * length_err
                                        if best_end is None or score < best_end[0]:
                                            best_end = (score, ec)
                                    if best_end is not None:
                                        end_cross = best_end[1]
                                if s_diff > args.bbox_margin:
                                    best_start = None
                                    e_idx = end_cross["idx0"]
                                    for sc in start_crossings:
                                        s_idx = sc["idx1"]
                                        if e_idx <= s_idx:
                                            continue
                                        seg_len = rec_cum_dists[e_idx] - rec_cum_dists[s_idx]
                                        length_err = abs(seg_len - ref_distance)
                                        s_diff = haversine_distance((sc["lat"], sc["lon"]), ref_start_coords)
                                        score = endpoint_weight * s_diff + length_weight * length_err
                                        if best_start is None or score < best_start[0]:
                                            best_start = (score, sc)
                                    if best_start is not None:
                                        start_cross = best_start[1]
                    # If still out of bounds, prioritize endpoint proximity over length.
                    if start_cross and end_cross:
                        s_diff = haversine_distance((start_cross["lat"], start_cross["lon"]), ref_start_coords)
                        e_diff = haversine_distance((end_cross["lat"], end_cross["lon"]), ref_end_coords)
                        if e_diff > args.bbox_margin and start_crossings:
                            s_idx = start_cross["idx1"]
                            best_end = None
                            for ec in end_crossings:
                                e_idx = ec["idx0"]
                                if e_idx <= s_idx:
                                    continue
                                e_diff = haversine_distance((ec["lat"], ec["lon"]), ref_end_coords)
                                if e_diff > args.bbox_margin:
                                    continue
                                score = endpoint_weight * e_diff
                                if best_end is None or score < best_end[0]:
                                    best_end = (score, ec)
                            if best_end is not None:
                                end_cross = best_end[1]
                        if s_diff > args.bbox_margin and end_crossings:
                            e_idx = end_cross["idx0"]
                            best_start = None
                            for sc in start_crossings:
                                s_idx = sc["idx1"]
                                if e_idx <= s_idx:
                                    continue
                                s_diff = haversine_distance((sc["lat"], sc["lon"]), ref_start_coords)
                                if s_diff > args.bbox_margin:
                                    continue
                                score = endpoint_weight * s_diff
                                if best_start is None or score < best_start[0]:
                                    best_start = (score, sc)
                            if best_start is not None:
                                start_cross = best_start[1]
                if start_cross:
                    start_coords = (start_cross["lat"], start_cross["lon"])
                else:
                    start_coords = (recorded_points[start_idx]['lat'], recorded_points[start_idx]['lon'])
                if end_cross:
                    end_coords = (end_cross["lat"], end_cross["lon"])
                else:
                    end_coords = (recorded_points[end_idx - 1]['lat'], recorded_points[end_idx - 1]['lon'])
                start_d = haversine_distance(start_coords, ref_start_coords)
                end_d = haversine_distance(end_coords, ref_end_coords)
                return start_coords, end_coords, start_d, end_d, start_cross, end_cross

            refined_window = final_start, final_end
            original_window = orig_start, orig_end
            selected_window, crossing_metrics, restored_crossings = select_crossing_window(
                refined_window, original_window,
                compute_crossings_and_diffs, args.bbox_margin)
            if restored_crossings:
                final_start, final_end = selected_window
                logging.info("Restored original DTW candidate for '%s' at [%d,%d): additional crossing retained within configured caps.",
                             seg_filename, final_start, final_end)
            def with_sparse_events(metrics):
                if (orig_start, orig_end) not in sparse_events:
                    return metrics
                start_coord, end_coord, start_diff, end_diff, start_event, end_event = metrics
                seed_start, seed_end = sparse_events[orig_start, orig_end]
                if seed_start is not None:
                    start_event = dict(seed_start)
                    start_coord = seed_start["lat"], seed_start["lon"]
                    start_diff = haversine_distance(start_coord, ref_start_coords)
                if seed_end is not None:
                    end_event = dict(seed_end)
                    end_coord = seed_end["lat"], seed_end["lon"]
                    end_diff = haversine_distance(end_coord, ref_end_coords)
                return start_coord, end_coord, start_diff, end_diff, start_event, end_event

            if (orig_start, orig_end) in sparse_events:
                selected_window = orig_start, orig_end
                crossing_metrics = with_sparse_events(compute_crossings_and_diffs(*selected_window))

            def evaluate_interval(window, metrics):
                _, _, start_diff, end_diff, start_crossing, end_crossing = metrics
                interval = shape_interval(recorded_points, rec_cum_dists, *window, start_crossing, end_crossing)
                if interval is None:
                    return None, "invalid boundary interval"
                ratio = (interval.finish_m - interval.start_m) / ref_distance if ref_distance > 0 else math.inf
                if args.min_length_ratio > 0 and ratio < args.min_length_ratio:
                    return None, f"length ratio {ratio:.3f} below min {args.min_length_ratio:.3f}"
                aligned = max(start_diff, end_diff) <= args.bbox_margin
                if not args.allow_length_mismatch and not aligned and abs(ratio - 1.0) > args.candidate_margin:
                    return None, f"length ratio {ratio:.3f} outside candidate margin"
                if not aligned and not args.skip_endpoint_checks:
                    return None, "endpoint deviation"
                key = interval.start_position, interval.finish_position
                if key not in attempted:
                    clipped = shape_interval_points(recorded_points, interval)
                    distance_m = interval.finish_m - interval.start_m
                    along = [0., *[rec_cum_dists[k] - interval.start_m
                                    for k in range(math.floor(key[0]) + 1, math.ceil(key[1]))],
                             distance_m]
                    failure = None
                    if enforce_passage and not enforce_single_passage(
                            clipped, 0, len(clipped), ref_start_coords, ref_end_coords,
                            args.passage_radius, args.passage_edge_frac):
                        failure = "single-passage check failed"
                    if not failure and (args.final_xtrack_p95_m > 0 or args.final_xtrack_max_m > 0):
                        p95, xmax = compute_xtrack_stats(
                            clipped, ref_points, lat_scale_ref, 0, len(clipped),
                            sample_max=args.final_xtrack_samples, ref_index=ref_index)
                        logging.info("Final xtrack for '%s': p95=%.2f m, max=%.2f m.",
                                     seg_filename, p95, xmax)
                        if args.final_xtrack_p95_m > 0 and p95 > args.final_xtrack_p95_m:
                            failure = "xtrack p95 gate"
                        if args.final_xtrack_max_m > 0 and xmax > args.final_xtrack_max_m:
                            failure = "xtrack max gate"
                    if not failure and envelope_radius > 0:
                        distances = [ref_index.distance(*_point_to_xy(
                            point["lat"], point["lon"], ref_start_coords, lat_scale_ref)) for point in clipped]
                        failure = envelope_window_failure(
                            distances, along, envelope_radius,
                            (int(args.envelope_allow_off[0]), args.envelope_allow_off[1]),
                            args.envelope_sample_max, args.strict_envelope_window_m,
                            args.strict_envelope_off_pct)
                    if failure:
                        attempted[key] = (None, failure)
                    else:
                        score, local = score_shape_window(
                            clipped, ref_shape, ref_distance, resample_count, shape_mode,
                            lat_scale_ref, _DTW_DISTANCE_FN,
                            args.dtw_window_m if args.dtw_window_max_avg > 0 else 0.)
                        failure = ("DTW average" if score >= args.dtw_threshold else
                                   "DTW window" if args.enforce_final_dtw_window and local is not None
                                       and local > args.dtw_window_max_avg else None)
                        attempted[key] = ((score, local), failure)
                _, failure = attempted[key]
                if failure:
                    return None, failure
                return interval, None

            interval, reason = evaluate_interval(selected_window, crossing_metrics)
            alternate = refined_window if selected_window == original_window else original_window
            if interval is None and selected_window != alternate:
                logging.info("Final validation rejected [%d,%d) for '%s' (%s); trying [%d,%d).",
                             *selected_window, seg_filename, reason, *alternate)
                selected_window = alternate
                crossing_metrics = compute_crossings_and_diffs(*selected_window)
                interval, reason = evaluate_interval(selected_window, crossing_metrics)
            if interval is None:
                logging.info("Rejected DTW winner for '%s' at [%d,%d): %s.",
                             seg_filename, *selected_window, reason)
                continue
            _, _, start_diff, end_diff, start_crossing, end_crossing = crossing_metrics
            final_start, final_end = interval.start, interval.end
            detected_distance = interval.finish_m - interval.start_m
            final_score, final_local = attempted[interval.start_position, interval.finish_position][0]
            logging.info("Final shape for '%s': discovery_dtw_avg=%.3f final_dtw_avg=%.3f final_dtw_window_max_avg=%s",
                         seg_filename, dtw_avg, final_score,
                         f"{final_local:.3f}" if final_local is not None else "off")
            dtw_avg = final_score
            if args.verbose:
                first = math.floor(interval.start_position)
                last = math.ceil(interval.finish_position)
                edge_lengths = (rec_cum_dists[k + 1] - rec_cum_dists[k] for k in range(first, last))
                gaps = []
                for a, b in zip(recorded_points[first:last], recorded_points[first + 1:last + 1]):
                    if a.get("time") is not None and b.get("time") is not None:
                        gap = (b["time"] - a["time"]).total_seconds()
                        if gap > 0:
                            gaps.append(gap)
                logging.info("Recording gaps for '%s': max_edge_m=%.2f max_positive_time_gap_s=%s",
                             seg_filename, max(edge_lengths, default=0.),
                             f"{max(gaps):.3f}" if gaps else "unavailable")
            logging.info("Detected start for '%s' is %.2f m from ref start (limit: %.2f m).",
                         seg_filename, start_diff, args.bbox_margin)
            logging.info("Detected end for '%s' is %.2f m from ref end (limit: %.2f m).",
                         seg_filename, end_diff, args.bbox_margin)
            logging.info("Detected segment length for '%s' is %.2f m; Reference segment length is %.2f m.",
                         seg_filename, detected_distance, ref_distance)
            start_time = recorded_points[final_start].get("time")
            end_time = recorded_points[final_end - 1].get("time")
            if start_time and end_time:
                raw_delta = (end_time - start_time).total_seconds()
                logging.info("Segment timestamps for '%s': start_idx=%d time=%s end_idx=%d time=%s raw_delta=%.2f",
                             seg_filename, final_start, start_time, final_end - 1, end_time, raw_delta)
            if start_crossing and end_crossing and start_crossing.get("time") and end_crossing.get("time"):
                crossing_delta = (end_crossing["time"] - start_crossing["time"]).total_seconds()
                logging.info("Crossing timestamps for '%s': start=%s end=%s delta=%.2f",
                             seg_filename, start_crossing["time"], end_crossing["time"], crossing_delta)
            if start_crossing and start_crossing.get("interp"):
                s_idx0 = start_crossing.get("idx0")
                s_idx1 = start_crossing.get("idx1")
                if s_idx0 is not None and s_idx1 is not None:
                    s_t0 = recorded_points[s_idx0].get("time")
                    s_t1 = recorded_points[s_idx1].get("time")
                    logging.info("Start interpolation for '%s': idx0=%d time0=%s idx1=%d time1=%s interp_time=%s",
                                 seg_filename, s_idx0, s_t0, s_idx1, s_t1, start_crossing.get("time"))
            if end_crossing and end_crossing.get("interp"):
                e_idx0 = end_crossing.get("idx0")
                e_idx1 = end_crossing.get("idx1")
                if e_idx0 is not None and e_idx1 is not None:
                    e_t0 = recorded_points[e_idx0].get("time")
                    e_t1 = recorded_points[e_idx1].get("time")
                    logging.info("Finish interpolation for '%s': idx0=%d time0=%s idx1=%d time1=%s interp_time=%s",
                                 seg_filename, e_idx0, e_t0, e_idx1, e_t1, end_crossing.get("time"))
            time_seconds = None
            if interval.start_time is not None and interval.finish_time is not None:
                time_seconds = (interval.finish_time - interval.start_time).total_seconds()
                if time_seconds < 0:
                    time_seconds = None
            time_str = str(datetime.timedelta(seconds=int(time_seconds))) if time_seconds is not None else "N/A"
            event_start, event_finish = interval.start_position, interval.finish_position
            for (prev_s, prev_e) in accepted_windows:
                overlap = max(0, min(event_finish, prev_e) - max(event_start, prev_s))
                if overlap <= 0:
                    continue
                denom = min(prev_e - prev_s, event_finish - event_start)
                if denom > 0 and overlap / denom > 0.9:
                    logging.info("Skipping near-duplicate match for '%s' at [%d,%d].", seg_filename, final_start, final_end)
                    logging.info("Rejected DTW winner for '%s' at [%d,%d): near-duplicate overlap.",
                                 seg_filename, final_start, final_end)
                    break
            else:
                accepted_windows.append((event_start, event_finish))
                final_start += offset
                final_end += offset
                for event in (start_crossing, end_crossing):
                    if event is not None:
                        event["idx0"] += offset
                        event["idx1"] += offset
                all_accepted_windows.append((final_start, final_end))
                match_num = len(results) + 1
                result = {
                    "match_num": match_num,
                    "segment": seg_filename,
                    "start_index": final_start,
                    "end_index": final_end,
                    "start_cross_idx0": start_crossing.get("idx0") if start_crossing else None,
                    "start_cross_idx1": start_crossing.get("idx1") if start_crossing else None,
                    "end_cross_idx0": end_crossing.get("idx0") if end_crossing else None,
                    "end_cross_idx1": end_crossing.get("idx1") if end_crossing else None,
                    "start_cross_interp": bool(start_crossing.get("interp")) if start_crossing else False,
                    "end_cross_interp": bool(end_crossing.get("interp")) if end_crossing else False,
                    "ref_distance": ref_distance,
                    "detected_distance": detected_distance,
                    "dtw_avg": dtw_avg,
                    "time_seconds": time_seconds,
                    "time_str": time_str,
                    "ref_start": f"({ref_start_coords[0]:.6f}, {ref_start_coords[1]:.6f})",
                    "ref_end": f"({ref_end_coords[0]:.6f}, {ref_end_coords[1]:.6f})",
                    "start_diff": start_diff,
                    "end_diff": end_diff,
                    "start_crossing": start_crossing,
                    "end_crossing": end_crossing
                }
                if coverage is not None:
                    radius = args.report_ordered_coverage_m
                    clipped = shape_interval_points(recorded_points, interval)
                    xy = [(point["lat"], point["lon"]) for point in clipped]
                    report = ordered_coverage(coverage, _points_to_xy(xy, ref_start_coords, lat_scale_ref), radius)
                    print(f"Ordered coverage for {seg_filename!r} [{final_start},{final_end}): "
                          f"{format_coverage(report, radius)}", file=sys.stderr)
                results.append(result)
                logging.info("Segment %s: indices (%d, %d), ref_dist=%.2f m, detected_dist=%.2f m, dtw_avg=%.2f, time=%s, start_diff=%.2f m, end_diff=%.2f m",
                             seg_filename, final_start, final_end, ref_distance, detected_distance, dtw_avg, time_str, start_diff, end_diff)
                if args.export_gpx:
                    export_filename = f"{os.path.splitext(args.export_gpx_file)[0]}_{seg_filename}_match{match_num}.gpx"
                    export_match_bundle(
                        result,
                        full_recording,
                        ref_points,
                        args.recorded,
                        seg_filename,
                        export_filename,
                        args.bbox_margin,
                        match_num,
                        args.line_length_m,
                    )
            break


def main() -> None:
    """
    Main routine: Parses command-line arguments, loads the recorded track and reference segments,
    finds candidate matches, and refines candidate boundaries in several stages:
      1. Coarse candidate selection (cumulative distance and DTW).
      2. Iterative grid refinement (with independent windows for start and end).
      3. Final local sliding-window endpoint anchoring.

    The detected segment’s boundaries are compared against the reference endpoints.
    By default, if the difference exceeds --bbox-margin, the segment is rejected.
    With the flag --skip-endpoint-checks the segment is stored (with a warning).
    Optionally, matched segments are exported as GPX tracks.
    Output includes both the reference segment's length and the detected segment's length.
    """
    parser = argparse.ArgumentParser(
        description="Measure elapsed time on reference segments within a recorded GPX track.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-r", "--recorded", required=True,
                        help="Path to the GPX file containing the recorded track.")
    parser.add_argument("-f", "--reference-folder", required=True,
                        help="Path to the folder containing reference GPX segment files.")
    parser.add_argument("-o", "--output-mode", choices=["stdout", "csv", "xlsx"], default="stdout",
                        help="Output format: pretty printed to STDOUT, CSV, or XLSX.")
    parser.add_argument("-O", "--output-file", default=None,
                        help="Output file path (required for CSV and XLSX outputs).")
    parser.add_argument("--candidate-margin", type=float, default=0.2,
                        help="Allowed variation (fraction) in candidate segment distance relative to reference.")
    parser.add_argument("--matching-preset", choices=["normal", "normal-widetrack", "tight", "loose", "loosest", "none", "standard"], default="normal",
                        help="Matching preset (default: normal); standard is a legacy alias for normal; normal-widetrack widens its envelope to 10 m.")
    parser.add_argument("--candidate-endpoint-margin-m", type=float, default=-1.0,
                        help="Start/end bbox margin in meters for candidate selection; negative uses --gps-error-m.")
    parser.add_argument("--envelope-max-m", type=float, default=None,
                        help="Max distance from reference polyline for envelope prefilter; negative uses --gps-error-m.")
    parser.add_argument("--envelope-allow-off", nargs=2, type=float, metavar=("POINTS", "METERS"),
                        default=(2, 100.0),
                        help="Allowed off-envelope samples per meters: <points> <meters>.")
    parser.add_argument("--envelope-sample-max", type=int, default=0,
                        help="Max number of samples per candidate for envelope prefilter; 0 uses all points.")
    parser.add_argument("--strict-envelope-window-m", type=float, default=None,
                        help="Enable strict envelope prefilter with a sliding window (meters); negative disables.")
    parser.add_argument("--strict-envelope-off-pct", type=float, default=None,
                        help="Allowed off-envelope percent per strict window (0 disables).")
    parser.add_argument("--prefilter-xtrack-p95-m", type=float, default=-1.0,
                        help="Enable x-track p95 prefilter (meters); negative disables.")
    parser.add_argument("--prefilter-xtrack-max-m", type=float, default=-1.0,
                        help="Enable x-track max prefilter (meters); negative disables.")
    parser.add_argument("--prefilter-xtrack-samples", type=int, default=80,
                        help="Number of samples for x-track prefilter (p95/max).")
    parser.add_argument("--final-xtrack-p95-m", type=float, default=-1.0,
                        help="Reject final matches if x-track p95 exceeds this (meters); negative disables.")
    parser.add_argument("--final-xtrack-max-m", type=float, default=-1.0,
                        help="Reject final matches if x-track max exceeds this (meters); negative disables.")
    parser.add_argument("--final-xtrack-samples", type=int, default=0,
                        help="Sample count for final x-track stats; 0 uses all points.")
    parser.add_argument("--allow-length-mismatch", action="store_true",
                        help="Allow final detected segment length to differ from reference beyond candidate-margin without rejecting the match.")
    parser.add_argument("--min-length-ratio", type=float, default=0.8,
                        help="Reject matches shorter than this fraction of reference length (0 disables).")
    parser.add_argument("--dtw-threshold", type=float, default=50,
                        help="Maximum allowed average DTW distance (m per resampled point) for a match.")
    parser.add_argument("--dtw-window-m", type=float, default=None,
                        help="DTW window length in meters for local max-avg checks; negative disables.")
    parser.add_argument("--dtw-window-max-avg", type=float, default=None,
                        help="Reject candidates whose max avg DTW within the window exceeds this; negative disables.")
    parser.add_argument("--dtw-penalty", choices=["linear", "quadratic", "huber"], default="linear",
                        help="Penalty function for DTW point distances.")
    parser.add_argument("--dtw-penalty-scale-m", type=float, default=10.0,
                        help="Scale for quadratic DTW penalty (meters).")
    parser.add_argument("--dtw-penalty-huber-k", type=float, default=5.0,
                        help="Huber k parameter for DTW penalty (meters).")
    parser.add_argument("--shape-mode", choices=["step_vectors", "heading", "centered", "auto"], default="step_vectors",
                        help="Shape representation used for DTW matching.")
    parser.add_argument("--gps-error-m", type=float, default=12.0,
                        help="Max expected GPS translation error (meters) for spatial gating.")
    parser.add_argument("--target-spacing-m", type=float, default=8.0,
                        help="Target spacing (meters) for adaptive resampling; <=0 disables.")
    parser.add_argument("--resample-max", type=int, default=400,
                        help="Maximum points for adaptive resampling.")
    parser.add_argument("--resample-count", type=int, default=200,
                        help="Fallback number of points for resampling segments when target-spacing-m <= 0.")
    parser.add_argument("--min-gap", type=int, default=1,
                        help="Minimum number of recorded points to skip after a match.")
    parser.add_argument("--bbox-margin", type=float, default=30,
                        help="Endpoint bbox expansion (meters) for start/end checks.")
    parser.add_argument("--single-passage", action="store_true",
                        help="Enforce that within the detected segment the trajectory enters the start buffer once at the beginning and the end buffer once at the end.")
    parser.add_argument("--passage-radius", type=float, default=30.0,
                        help="Radius in meters for start/end buffers used by --single-passage (defaults close to bbox-margin).")
    parser.add_argument("--passage-edge-frac", type=float, default=0.10,
                        help="How close to the segment edges the start/end buffer touches must occur (fraction of traveled distance).")
    parser.add_argument("--iterative-window-start", type=float, default=None,
                        help="Start search radius in meters (preset default: loose/loosest 200; others 50).")
    parser.add_argument("--iterative-window-end", type=float, default=None,
                        help="Finish search radius in meters (preset default: loose/loosest 200; others 50).")
    parser.add_argument("--penalty-weight", type=float, default=2.0,
                        help="Weight for the Euclidean endpoint penalty in grid refinement (formerly lambda-weight).")
    parser.add_argument("--anchor-beta1", type=float, default=1.0,
                        help="Weight for the DTW cost on the start subsegment in endpoint anchoring.")
    parser.add_argument("--anchor-beta2", type=float, default=1.0,
                        help="Weight for the DTW cost on the end subsegment in endpoint anchoring.")
    parser.add_argument("--endpoint-spatial-weight", type=float, default=0.25,
                        help="Spatial penalty weight applied during endpoint refinement.")
    parser.add_argument("--crossing-endpoint-weight", type=float, default=1.0,
                        help="Weight for endpoint proximity when selecting crossing pairs.")
    parser.add_argument("--crossing-shape-weight", type=float, default=1.0,
                        help="Weight for local shape matching when selecting crossings.")
    parser.add_argument("--crossing-shape-window-frac", type=float, default=0.2,
                        help="Fraction of reference distance for local crossing shape context and comparison sample budget.")
    parser.add_argument("--crossing-shape-window-min", type=int, default=3,
                        help="Minimum number of points for local crossing shape matching.")
    parser.add_argument("--line-length-m", type=float, default=8.0,
                        help="Start/finish line length in meters (total length, not half).")
    parser.add_argument("--marker-circle-m", type=float, default=10.0,
                        help="Default virtual circle radius (meters) for point marker mode.")
    parser.add_argument("--marker-start-circle-m", type=float, default=-1.0,
                        help="Start marker circle radius (meters); negative uses --marker-circle-m.")
    parser.add_argument("--marker-finish-circle-m", type=float, default=-1.0,
                        help="Finish marker circle radius (meters); negative uses --marker-circle-m.")
    parser.add_argument("--marker-trap-circle-m", type=float, default=-1.0,
                        help="Trap marker circle radius (meters); negative uses --marker-circle-m.")
    parser.add_argument("--crossing-length-weight", type=float, default=-1.0,
                        help="Weight for length error when selecting crossing pairs; negative enables auto-tuning.")
    parser.add_argument("--crossing-window-max", type=float, default=None,
                        help="Maximum along-track crossing search distance (meters) on either side of each boundary; preset default: tight/normal/normal-widetrack/none 20, loose 100, loosest 200.")
    parser.add_argument("--crossing-edge-window-s", type=float, default=1.0,
                        help="Edge window in seconds for start/end line crossing search (converted using median sampling rate).")
    parser.add_argument("--crossing-expand-mode", default="ratio",
                        choices=["fixed", "ratio"],
                        help="How to expand crossing search windows when no crossings are found (fixed or ratio).")
    parser.add_argument("--crossing-expand-k", type=float, default=1.0,
                        help="Scale factor for ratio-based crossing window expansion.")
    parser.add_argument("--endpoint-window-start", type=float, default=10.0,
                        help="Local sliding window (meters) for refining the start boundary.")
    parser.add_argument("--endpoint-window-end", type=float, default=10.0,
                        help="Local sliding window (meters) for refining the end boundary.")
    parser.add_argument("--no-refinement", action="store_true",
                        help="Disable final boundary refinements; use DTW-selected candidate indices as the result.")
    # By default segments are rejected when boundaries deviate beyond --bbox-margin.
    parser.add_argument("--skip-endpoint-checks", action="store_true",
                        help="Do not reject segments that deviate beyond --bbox-margin (only log a warning).")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Enable verbose logging (INFO level).")
    parser.add_argument("-d", "--debug", action="store_true",
                        help="Enable debug logging (DEBUG level).")
    parser.add_argument("--export-gpx", action="store_true",
                        help="Export matched segments as individual GPX tracks.")
    parser.add_argument("--export-gpx-file", default="matched_segments.gpx",
                        help="Output GPX file for exporting matched segments.")
    parser.add_argument("--export-unmatched-gpx", action="store_true",
                        help="Export unmatched recorded segments as a single GPX with multiple tracks.")
    parser.add_argument("--export-unmatched-gpx-file", default="unmatched_segments.gpx",
                        help="Output GPX file for exporting unmatched recorded segments.")
    parser.add_argument("--export-unmatched-min-m", type=float, default=-1.0,
                        help="Minimum length (meters) for unmatched segment export; negative disables.")
    parser.add_argument("--export-unmatched-max-m", type=float, default=-1.0,
                        help="Maximum length (meters) for unmatched segment export; negative disables.")
    parser.add_argument("--dump-candidates-gpx", default=None,
                        help="If set, dumps per start-bbox run the candidate segments (after bbox filters) into GPX files. Use placeholders {ref}, {run}, {rs}, {re}, {n}.")
    parser.add_argument("--group-by-segment", action="store_true",
                        help="Group output by segment name; otherwise results are sorted by start index.")
    parser.add_argument("--enforce-final-dtw-window", action="store_true",
                        help="Also enforce the local DTW threshold after crossing refinement (default off).")
    parser.add_argument("--report-ordered-coverage-m", type=coverage_radius,
                        help="Report ordered reference coverage at this radius in meters (default off).")
    args = parser.parse_args()
    apply_matching_preset(args)
    if not math.isfinite(args.crossing_window_max) or args.crossing_window_max < 0:
        parser.error('--crossing-window-max must be finite and nonnegative (meters).')
    args.crossing_window_max_m = args.crossing_window_max
    for window_key in ('endpoint_window_start', 'endpoint_window_end',
                       'iterative_window_start', 'iterative_window_end'):
        value = getattr(args, window_key)
        if not math.isfinite(value) or value < 0:
            parser.error('--' + window_key.replace('_', '-') + ' must be finite and nonnegative (meters).')
    if not math.isfinite(args.crossing_edge_window_s):
        parser.error('--crossing-edge-window-s must be finite (seconds).')
    if not 0 < args.crossing_shape_window_frac <= 1:
        parser.error('--crossing-shape-window-frac must be in (0, 1].')
    log_level = logging.WARNING
    if args.verbose:
        log_level = logging.INFO
    if args.debug:
        log_level = logging.DEBUG
    logging.basicConfig(level=log_level, format="%(asctime)s [%(levelname)s] %(message)s")

    global _DTW_DISTANCE_FN
    _DTW_DISTANCE_FN = make_dtw_distance(
        args.dtw_penalty,
        args.dtw_penalty_scale_m,
        args.dtw_penalty_huber_k,
    )

    if args.output_mode in ["csv", "xlsx"] and not args.output_file:
        parser.error("Output file must be provided for CSV or XLSX outputs.")

    if args.verbose:
        log_config(args, "Initial")
    logging.info("Loading recorded track: %s", args.recorded)
    recorded_gpx = read_gpx(args.recorded, "Recorded")
    recorded_points = _flatten_track_points_from_gpx(recorded_gpx)
    logging.debug("Loaded %d points from %s.", len(recorded_points), args.recorded)
    parts = recorded_parts(recorded_gpx)
    del recorded_gpx
    if not recorded_points:
        logging.error("No points found in recorded GPX file: %s", args.recorded)
        return

    logging.info("Loading reference segments from folder: %s", args.reference_folder)
    ref_defs = load_reference_definitions(args.reference_folder)
    if not ref_defs:
        logging.error("No valid reference GPX files found in: %s", args.reference_folder)
        return

    # Precompute cumulative distances for the recorded track.
    rec_cum_dists: List[float] = [0.0]
    for i in range(1, len(recorded_points)):
        d = haversine_distance((recorded_points[i-1]['lat'], recorded_points[i-1]['lon']),
                               (recorded_points[i]['lat'], recorded_points[i]['lon']))
        rec_cum_dists.append(rec_cum_dists[-1] + d)
    median_dt = compute_median_time_step(recorded_points)
    if median_dt is not None:
        logging.info("Recorded GPX median sampling interval: %.3f s", median_dt)
    if args.verbose:
        adjusted = argparse.Namespace(**vars(args))
        adjusted.median_sampling_s = median_dt
        log_config(adjusted, "Post-load")

    results: List[Dict[str, Any]] = []
    all_accepted_windows: List[Tuple[int, int]] = []
    for seg_filename, ref_def in ref_defs.items():
        logging.info("Processing reference segment: %s", seg_filename)
        mode = ref_def.get("mode", "shape")
        ref_points = ref_def.get("shape_points", [])
        for warn_msg in ref_def.get("warnings", []):
            logging.warning("Reference '%s': %s", seg_filename, warn_msg)
        if mode == "marker_invalid":
            logging.warning("Reference '%s' contains partial start/finish markers; skipping (shape mode disabled for markerized references).", seg_filename)
            continue
        if mode == "shape" and not ref_points:
            logging.warning("Reference segment %s has no points; skipping.", seg_filename)
            continue
        if mode != "shape":
            if mode in ("point", "hybrid") and ref_def.get("start_point") and ref_def.get("finish_point"):
                sp = ref_def["start_point"]
                fp = ref_def["finish_point"]
                logging.info(
                    "Reference '%s' (%s) start point: (%.6f, %.6f), finish point: (%.6f, %.6f), traps=%d",
                    seg_filename, mode, sp["lat"], sp["lon"], fp["lat"], fp["lon"], len(ref_def.get("trap_points", []))
                )
            if mode in ("line", "hybrid") and ref_def.get("start_line") and ref_def.get("finish_line"):
                sl = ref_def["start_line"]
                fl = ref_def["finish_line"]
                logging.info(
                    "Reference '%s' (%s) start line: ((%.6f, %.6f),(%.6f, %.6f)), finish line: ((%.6f, %.6f),(%.6f, %.6f))",
                    seg_filename, mode,
                    sl[0]["lat"], sl[0]["lon"], sl[1]["lat"], sl[1]["lon"],
                    fl[0]["lat"], fl[0]["lon"], fl[1]["lat"], fl[1]["lon"],
                )
            marker_matches = find_marker_mode_matches(recorded_points, ref_def, args, seg_filename)
            if not marker_matches:
                logging.info("No matching segments found for reference '%s'.", seg_filename)
                continue
            accepted_marker_windows: Dict[str, List[Tuple[float, float]]] = {}
            if args.verbose:
                marker_cfg = argparse.Namespace(
                    ref_segment=seg_filename,
                    marker_mode=mode,
                    marker_circle_m=args.marker_circle_m,
                    marker_start_circle_m=args.marker_start_circle_m,
                    marker_finish_circle_m=args.marker_finish_circle_m,
                    marker_trap_circle_m=args.marker_trap_circle_m,
                )
                log_config(marker_cfg, "Segment")
            for candidate in marker_matches:
                final_start = candidate["start_index"]
                final_end = candidate["end_index"]
                if final_end <= final_start:
                    continue
                start_crossing = candidate.get("start_crossing")
                end_crossing = candidate.get("end_crossing")
                detected_distance = (crossing_distance_along_track(recorded_points, rec_cum_dists, end_crossing)
                                     - crossing_distance_along_track(recorded_points, rec_cum_dists, start_crossing))
                if detected_distance <= 0:
                    continue
                ref_distance = float(candidate.get("ref_distance", 0.0) or 0.0)
                if args.min_length_ratio > 0 and ref_distance > 0:
                    # Circle timing omits the start/finish radii. Account for
                    # those geometric omissions without depending on which
                    # recorded samples bracket the interpolated crossings.
                    length_ratio = (detected_distance + candidate.get('length_boundary_allowance_m', 0.0)) / ref_distance
                    if length_ratio + 1e-9 < args.min_length_ratio:
                        logging.warning(
                            "Rejected marker match for '%s': length ratio %.3f below min %.3f.",
                            candidate["segment_name"], length_ratio, args.min_length_ratio,
                        )
                        continue
                start_crossing = candidate.get("start_crossing")
                end_crossing = candidate.get("end_crossing")
                start_diff = float(candidate.get("start_diff", 0.0))
                end_diff = float(candidate.get("end_diff", 0.0))
                ref_start_coords = candidate["ref_start_coords"]
                ref_end_coords = candidate["ref_end_coords"]
                if args.final_xtrack_p95_m > 0 or args.final_xtrack_max_m > 0:
                    if len(ref_points) >= 2:
                        lat_scale_ref = sum(p["lat"] for p in ref_points) / len(ref_points)
                        p95, xmax = compute_xtrack_stats(
                            recorded_points, ref_points, lat_scale_ref, final_start, final_end, sample_max=args.final_xtrack_samples
                        )
                        if p95 is not None and xmax is not None:
                            logging.info("Final xtrack for '%s': p95=%.2f m, max=%.2f m.",
                                         candidate["segment_name"], p95, xmax)
                            if args.final_xtrack_p95_m > 0 and p95 > args.final_xtrack_p95_m:
                                continue
                            if args.final_xtrack_max_m > 0 and xmax > args.final_xtrack_max_m:
                                continue
                    else:
                        logging.info("Skipping final xtrack gate for '%s': reference has no shape points.",
                                     candidate["segment_name"])
                time_seconds = None
                if start_crossing and end_crossing and start_crossing.get("time") and end_crossing.get("time"):
                    time_seconds = (end_crossing["time"] - start_crossing["time"]).total_seconds()
                if time_seconds is None and not (start_crossing.get('trap_midpoint') or end_crossing.get('trap_midpoint')):
                    time_seconds = measure_segment_time(recorded_points, final_start, final_end)
                time_str = str(datetime.timedelta(seconds=int(time_seconds))) if time_seconds is not None else "N/A"
                accepted_windows = accepted_marker_windows.setdefault(candidate['segment_name'],[])
                if start_crossing.get('trap_midpoint') or end_crossing.get('trap_midpoint'):
                    dedupe_start = start_crossing.get('position',float(final_start))
                    dedupe_end = end_crossing.get('position',float(final_end-1))
                else:
                    dedupe_start, dedupe_end = float(final_start),float(final_end)
                for (prev_s, prev_e) in accepted_windows:
                    overlap = max(0, min(dedupe_end, prev_e) - max(dedupe_start, prev_s))
                    if overlap <= 0:
                        continue
                    denom = min(prev_e - prev_s, dedupe_end - dedupe_start)
                    if denom > 0 and overlap / denom > 0.9:
                        logging.info("Skipping near-duplicate marker match for '%s' at [%d,%d].",
                                     candidate["segment_name"], final_start, final_end)
                        break
                else:
                    accepted_windows.append((dedupe_start, dedupe_end))
                    all_accepted_windows.append((final_start, final_end))
                    match_num = len(results) + 1
                    result = {
                        "match_num": match_num,
                        "segment": candidate["segment_name"],
                        "start_index": final_start,
                        "end_index": final_end,
                        "start_cross_idx0": start_crossing.get("idx0") if start_crossing else None,
                        "start_cross_idx1": start_crossing.get("idx1") if start_crossing else None,
                        "end_cross_idx0": end_crossing.get("idx0") if end_crossing else None,
                        "end_cross_idx1": end_crossing.get("idx1") if end_crossing else None,
                        "start_cross_interp": bool(start_crossing.get("interp")) if start_crossing else False,
                        "end_cross_interp": bool(end_crossing.get("interp")) if end_crossing else False,
                        "ref_distance": ref_distance,
                        "detected_distance": detected_distance,
                        "dtw_avg": float(candidate.get("dtw_avg", 0.0)),
                        "time_seconds": time_seconds,
                        "time_str": time_str,
                        "ref_start": f"({ref_start_coords[0]:.6f}, {ref_start_coords[1]:.6f})",
                        "ref_end": f"({ref_end_coords[0]:.6f}, {ref_end_coords[1]:.6f})",
                        "start_diff": start_diff,
                        "end_diff": end_diff,
                        "start_crossing": start_crossing,
                        "end_crossing": end_crossing
                    }
                    results.append(result)
                    logging.info(
                        "Segment %s (%s): indices (%d, %d), ref_dist=%.2f m, detected_dist=%.2f m, time=%s, start_diff=%.2f m, end_diff=%.2f m",
                        candidate["segment_name"], mode, final_start, final_end, ref_distance, detected_distance,
                        time_str, start_diff, end_diff,
                    )
                    if args.export_gpx:
                        safe_seg = candidate["segment_name"].replace(os.sep, "_").replace(":", "-")
                        export_filename = f"{os.path.splitext(args.export_gpx_file)[0]}_{safe_seg}_match{match_num}.gpx"
                        export_match_bundle(
                            result,
                            recorded_points,
                            ref_points,
                            args.recorded,
                            candidate["segment_name"],
                            export_filename,
                            args.bbox_margin,
                            match_num,
                            args.line_length_m,
                            start_line_points=candidate.get("start_line"),
                            finish_line_points=candidate.get("finish_line"),
                        )
            continue
        @cache
        def get_ref_index():
            latitude = sum(point["lat"] for point in ref_points) / len(ref_points)
            vertices = [(point["lat"], point["lon"]) for point in ref_points]
            return PolylineIndex(_points_to_xy(vertices, vertices[0], latitude))

        for part_number, (offset, stop) in enumerate(parts, 1):
            if stop - offset < 2:
                continue
            if len(parts) > 1:
                logging.info("Shape search part %d: global samples [%d,%d).", part_number, offset, stop)
            match_shape_part(recorded_points[offset:stop], rec_cum_dists[offset:stop],
                             recorded_points, offset, part_number, len(parts) > 1, ref_points,
                             seg_filename, args, get_ref_index, results, all_accepted_windows)
    if results:
        if args.group_by_segment:
            results.sort(key=lambda r: (r["segment"], r["start_index"], -(r["end_index"] - r["start_index"])))
        else:
            results.sort(key=lambda r: (r["start_index"], -(r["end_index"] - r["start_index"])))
        output_results(results, args.output_mode, args.output_file, detailed_stdout=(args.verbose or args.debug))
    else:
        logging.info("No matching segments detected in the recorded track.")

    if args.export_unmatched_gpx:
        n_points = len(recorded_points)
        unmatched_windows: List[Tuple[int, int]] = []
        if all_accepted_windows:
            all_accepted_windows.sort()
            merged: List[List[int]] = []
            for s, e in all_accepted_windows:
                if not merged or s > merged[-1][1]:
                    merged.append([s, e])
                else:
                    merged[-1][1] = max(merged[-1][1], e)
            cursor = 0
            for s, e in merged:
                if cursor < s:
                    unmatched_windows.append((cursor, s))
                cursor = max(cursor, e)
            if cursor < n_points:
                unmatched_windows.append((cursor, n_points))
        else:
            unmatched_windows.append((0, n_points))
        if len(parts) > 1:
            boundaries = [part[1] for part in parts]
            split_windows = []
            for start, end in unmatched_windows:
                first = bisect.bisect_right(boundaries, start)
                last = bisect.bisect_left(boundaries, end)
                edges = [start, *boundaries[first:last], end]
                split_windows.extend(zip(edges, edges[1:]))
            unmatched_windows = split_windows
        if unmatched_windows:
            export_unmatched_segments(
                recorded_points,
                unmatched_windows,
                args.recorded,
                args.export_unmatched_gpx_file,
                rec_cum_dists=rec_cum_dists,
                min_length_m=args.export_unmatched_min_m,
                max_length_m=args.export_unmatched_max_m,
            )
        else:
            logging.info("No unmatched segments to export.")

if __name__ == "__main__":
    main()
