# Exact shape-matching performance improvements implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce matching time while reproducing the baseline's results and diagnostics.

**Architecture:** Keep the existing projections and point-to-edge formula. Index the immutable reference edges once per reference, reuse parsed GPX objects, then eliminate a redundant alignment.

**Tech Stack:** Python 3 standard library, gpxpy, existing FastDTW, unittest.

**Spec:** [Design, fixtures and baseline procedure](../specs/2026-12-01-shape-matching.md), contract P, and [repository requirements](../../../AGENTS.md).

## Global Constraints

- Use the original recorded points, indices and timestamps. All existing presets, explicit overrides and per-reference evaluation apply.
- Compare stdout, GPX payloads and normalized verbose traces exactly against a fresh run of the same revision before optimization. Measure CPU time separately from instrumented timings.
- Use the existing runtime dependencies. Scope the index to one reference. Keep private recordings outside Git.

## Review Focus

- P1 handles exact radius equality, nearly tied edges and spatially overlapping branches.
- P1 handles empty, single-point and repeated-vertex polylines.
- P2 preserves statistics for empty tracks, multiple track segments and quiet versus verbose runs.
- P2 preserves the parse failure and file identity for unreadable/malformed GPX.
- P3 proves the endpoint identity on repeated geometry and different candidate sample counts.

---

## File map

Create `shape_spatial.py` for the index, `tests/test_shape_performance.py` for differential tests and `tests/tools/benchmark_shape_matching.py` for repeatable CLI timings. Integrate in `gpx-segment-timer.py`. Keep the brute-force distance function as an independent test oracle. Add the benchmark invocation to `tests/README.md`.

### P1. Index reference edges for exact distance queries

**Interfaces.** `shape_spatial.PolylineIndex(vertices: Sequence[tuple[float, float]])` exposes `distance(x: float, y: float) -> float`. Extend the matcher's `compute_xtrack_stats` and `find_all_segment_matches` with an optional keyword-only `ref_index=None`. Existing callers can supply only the original arguments.

- [ ] Write `test_index_equals_scan`. On fixed-seed queries, assert `index.distance(x, y) == point_to_polyline_distance_xy(x, y, vertices)`. Include a self-crossing, duplicate vertices, horizontal/vertical long edges, coordinates on a vertex and exactly at a 10 m threshold. Empty/singleton must return infinity. Add `test_cli_reuses_one_index_per_reference` with strict envelope, sampled prefilter and final x-track enabled.
- [ ] Run `python3 -B -m unittest discover -s tests -p test_shape_performance.py -v`. Confirm the missing index or repeated construction causes the expected failure.
- [ ] Implement a balanced bounding-box tree with at most eight edges per leaf. Split at the median edge center along the widest axis. Visit boxes by lower bound on distance. Round bounds conservatively outwards and allow equality through pruning. Evaluate surviving edges using the baseline clamped projection and hypot arithmetic, including zero-length edges. Project using the same origin and latitude at each call site. For shape mode, move the existing rhomboid rejection into a shared predicate called before index construction in main; keep the same skip diagnostic and preserve early rejection for direct discovery callers. Pass the same index to discovery and final x-track, then release it before the next reference. Preserve sampling, sort and percentile semantics.
- [ ] Add benchmark CLI `python3 tests/tools/benchmark_shape_matching.py --script ./gpx-segment-timer.py -r example.gpx -f segments --matching-preset loose --repeat 3`. Run each matcher in a fresh subprocess, collect elapsed and child CPU time, report medians, interpreter/backend and row counts. Run the same command against a baseline checkout and on the private normal case. Run the P1 tests and the design's release checks. Require identical distances and output, and a repeatable public speedup. The previous index prototype achieved 48.82→27.78 CPU seconds on one machine; this is a comparison point, not a portable time limit.
- [ ] Commit the index, integration, benchmark, tests and benchmark usage as `index reference edges for exact envelope distances`.

### P2. Parse input GPX documents once

**Files and interfaces.** In `gpx-segment-timer.py` at `log_gpx_input_stats`, `load_gpx_points`, `load_reference_definitions` and `main`, introduce `read_gpx(filepath: str, stats_label: str | None = None) -> gpxpy.gpx.GPX`. Use the existing `_flatten_track_points_from_gpx(gpx)`. Preserve `load_gpx_points(filepath)` for the debug script. Tests belong in `tests/test_shape_performance.py`.

- [ ] Write `test_one_parse_per_input` using a spy on `gpxpy.parse`: one recording and two references must give exactly three calls in quiet and verbose mode. Assert the existing stats messages including per-track point/segment counts on a multitrack fixture, correct quiet stdout, and original exception type/diagnostic when parsing fails.
- [ ] Run the P1 unittest command with `-k parse`. Verify the baseline double-read fails the count.
- [ ] Read each file once with the existing encoding, derive statistics from the GPX object only when logged, then use the same object for coordinates or marker definitions. On a stats-labelled input preserve the existing failure diagnostic and propagate the load failure.
- [ ] Rerun the performance test module, both marker CLI test modules and the exact-output replay. Compare timings with P1 alone.
- [ ] Commit the loader and tests as `reuse parsed GPX inputs for statistics`.

### P3. Remove endpoint-constrained DTW that returns its input

**Files and interfaces.** In `gpx-segment-timer.py`, the closed-path alignment in `refine_boundaries_using_warping_path` at baseline line 1562 feeds `refine_boundaries_iteratively` at line 2888. The latter already accepts the original half-open indices. Test in `tests/test_shape_performance.py`.

- [ ] Characterize the old helper on straight, repeated and stationary geometry and on unequal recorded/comparison counts: assert the returned pair equals `(start, end)` for valid shape candidates. Add `test_grid_receives_winner_without_extra_alignment` spying on the grid arguments and on centered alignment calls between winner selection and grid entry.
- [ ] Run the P1 unittest command with `-k alignment`. Confirm the existing extra call. In a closed alignment, the first path pair is (0,0) and the last is (last,last); the helper takes exactly those extrema.
- [ ] Pass the discovery winner directly to the grid. Remove that helper and reference resampling used exclusively by it after checking callers with `rg`. Retain the grid, endpoint refinement, crossing-pair scoring and candidate DTW. Keep the durable regression on caller behavior after removing the old-helper characterization.
- [ ] Run the full P1 verification and benchmark again. Separately profile the dense case to report remaining FastDTW calls. The earlier Jinacovice run spent 89.7 of 128.2 seconds in 9,355 calls. A native backend is a follow-up experiment: compare per-candidate paths, ties, global/local costs for all supported penalties and shape modes, final rows and GPX before proposing a dependency or backend change.
- [ ] Commit the matcher and regression as `skip redundant endpoint alignment before grid refinement`.
