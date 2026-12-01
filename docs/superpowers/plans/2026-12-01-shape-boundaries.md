# Shape boundaries and final acceptance implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure and validate the shape traversal that actually occurred, including sparse crossings and explicit recording breaks.

**Architecture:** Keep an event interval for measurement and its enclosing raw sample slice for export. Carry GPX continuity through shape discovery and refinement, then run all final gates on one selected interval.

**Tech Stack:** Python 3, gpxpy, existing FastDTW, unittest and the manifest runner.

**Spec:** [Design and reproducible cases](../specs/2026-12-01-shape-matching.md), contracts B, D and A, and [repository requirements](../../../AGENTS.md). Can run after the performance plan or against its own fresh baseline.

## Global Constraints

- Reference analyses are independent. Same-reference recovery must preserve existing observed ends, forward order, physical caps and endpoint margins.
- Retain original samples and bracket indices. `--min-length-ratio` defaults to 0.8. Extra on-course distance is allowed. Keep marker start exit, finish entry and trap midpoint semantics.
- Endpoint windows default to 10 m. Initial crossing context is 1 s. Crossing caps are 20 m for tight/normal/normal-widetrack/none, 100 m for loose and 200 m for loosest. Preserve explicit overrides.
- Synchronize `README.md` and `AGENTS.md` with each finalized behavior. Keep the compact table usable without verbose logging.

## Review Focus

- B1 covers a distant fix after the finish, partial crossings, both events in one edge and missing clocks.
- B2 covers a match in the second track, global indices, and unmatched export at a GPX break.
- B3 covers a final-sample-only finish, two outside samples bracketing a line, and a near miss outside the finite line.
- B4 covers a reverse recrossing beside a valid crossing and opt-in single passage on a repeated reference.
- B5 covers late fallback selecting a different interval and an eligible runner-up after a rejected winner.

---

## File map

Function locations below refer to baseline 80c950a. B1 edits the grid and the shape path in main (lines 1671 and 2882 onward). B2 touches GPX loading, main and unmatched export (151, 2619, 2264). B3 changes candidate generation (1940 onward). B4 changes crossing selection and passage gating (2990, 3272). B5 shares discovery scoring (2082) with final acceptance (3191 onward) and the debug reader (tools/debug_match_metrics.py, 184).

Use the existing CLI in `gpx-segment-timer.py`; keep the marker pipeline separate. Use `tools/debug_match_metrics.py` for inspection of the same selected shape interval. Create `tests/test_shape_boundaries.py` for helper and subprocess regressions. Use generated temporary GPX documents, following `tests/test_marker_cli.py`. Document event distance, continuity, discovery and gate behavior in `README.md` and `AGENTS.md`.

### B1. Measure between the selected events

**Interfaces.** Add `shape_interval(points, cumulative, start: int, end: int, start_cross: dict | None, finish_cross: dict | None) -> ShapeInterval | None` in the matcher. `ShapeInterval` holds fractional original start/finish positions, event distances along track, start/finish times and the enclosing half-open global slice. `shape_interval_points(points, interval) -> list[dict]` returns fractional endpoints and interior samples in order. Original export brackets can extend beyond these positions.

- [ ] Write `test_distant_fix_does_not_inflate_distance`: the straight probe must print 199.78 m with or without the 350 m fix. In `test_interval_endpoints` use cumulative [0,20,40], event fractions 0.25 and 0.75 on the first edge, and assert 10 m; missing crossings use sample indices start and end−1. Check mixed observed/sample time subtraction, missing clock → unavailable, reversed event order → invalid. GPX retains both original brackets. A grid test with zero endpoint penalty, points at 0,40,80,120,160 m and an 80 m target from index 0 must select exclusive end 3 even when later samples are present.
- [ ] Run `python3 -B -m unittest discover -s tests -p test_shape_boundaries.py -v`; observe the inflated distance or missing interval failure.
- [ ] Use crossing `idx0/idx1/fraction` to interpolate position and cumulative distance, including exact vertices. Rebuild the interval after *every* boundary adjustment and fallback. Apply the 0.8 floor and existing length policy to the resulting event distance. Compute time from each selected boundary independently. Keep the raw slice for tables/exports and avoid duplicate endpoints when clipping. Audit the pre-event uses in the iterative grid, crossing expansion and fallback: an exclusive j represents the last included sample j−1; keep inclusive discovery e distinct. Align the debug tool's embedded-reference measurement with exported crossing tracks; label a legacy raw-slice diagnostic when event information is unavailable.
- [ ] Rerun the focused command and real-world replay. Derive expected distances independently from original edge fractions; list changes in distance, elapsed time or decisions by occurrence. Preserve valid marker outputs.
- [ ] Commit as `measure shape matches between their actual boundary events`, including tests and synchronized docs.

### B2. Prevent shape evidence from bridging GPX breaks

**Interfaces.** `recorded_parts(gpx) -> list[tuple[int, int]]` returns the global half-open ranges of nonempty original track segments. Retain the flattened recorded point list for existing callers and markers. Shape operations take one continuous part at a time; convert local indices/brackets to global indices once, before output and merging.

- [ ] Add `test_explicit_break_blocks_shape`: the 160 m missing middle across two segments gives zero rows. The same coordinates in one continuous segment give one. In `test_second_part_indices_and_exports`, prepend a disconnected recording of known size N; compare the valid row with the standalone result, with all reported bracket indices shifted by N, the same time and distance, and no unmatched export track bridging a break. Repeat with empty segments and with two tracks.
- [ ] Run the boundary unittest command with `-k part` and `-k break` separately. Confirm the baseline cross-break match.
- [ ] Derive ranges at load time. Partition candidate search, distance/time windows, shape sampling, fallback, pair scoring and diagnostics at the part boundary. Preserve per-reference order, global candidate dump filenames/indices and result numbering. Intersect unmatched windows with real ranges before applying unmatched length filters. State the revised flattening rule explicitly. Inside a continuous part, expose largest raw edge length and positive timestamp gap in verbose diagnostics for a final shape match; absent/reversed clocks give unavailable time evidence.
- [ ] Run focused tests, including earlier boundary and marker exports, and the design's real-data comparison (single-part fixtures should retain B1 results).
- [ ] Commit as `respect recorded GPX breaks during shape matching`.

### B3. Discover sparse start and finish events

**Interfaces.** In `find_all_segment_matches` add edge-derived seeds alongside current sample-based seeds. `shape_boundary_seeds(points, anchor, normal, bbox, half_line_m) -> list[dict]` returns forward-ordered original crossing dictionaries for edges intersecting the finite line inside the candidate bbox. Associate each with its existing visit/run or a new between-samples visit.

- [ ] Add `test_only_last_sample_reaches_finish` and `test_line_crossings_between_outside_samples` from the sparse probes. Assert one row, equal crossing positions and elapsed time with/without a trailing fix. Add lateral-offset negative outside the line with no sample in the endpoint box, a shared on-line vertex counted once and two disjoint traversals.
- [ ] Run the boundary tests and confirm missing detections. Check both recording rates and endpoint locations by using the same continuous path sampled at 1/5/10/20 Hz and irregular intervals.
- [ ] Include index N−1 in inclusive end candidates (`bisect` upper search bound N). For sparse seeds use fractional event distances in the candidate length window and a clipped comparison copy for envelope/DTW. Keep original brackets for final refinement, with observed seed events available under their physical caps. Deduplicate identical seeds, preserve legacy sample candidates and their ordering on ties. Do not silently expand the endpoint boxes.
- [ ] Run focused and manifest checks. Compare candidate counts and runtime on dense fixtures; the sparse path should add work only for boundary visits missed by vertex discovery.
- [ ] Commit as `discover shape boundaries on sparse recording edges`.

### B4. Resolve ambiguous crossings and apply single passage

**Interfaces.** Reuse `compute_crossings_and_diffs` and its existing pair/local-shape scoring in the CLI. Add `single_passage_eligible(ref_points, radius_m, edge_frac) -> bool`; `enforce_single_passage` remains the candidate check. The flag is off by default.

- [ ] Add `test_choose_forward_shape_consistent_crossing`: construct a +x approach, reverse recrossing and final +x departure, all within the loose crossing cap, with asymmetrical outgoing context distinguishing the timed start. Assert the event time at the matching departure, including when both endpoint distances pass. Use a straight 0→100 m reference, with an earlier short out-and-back over x=0, followed by the uninterrupted departure. Assert the start is the last forward crossing before that departure. Add `test_single_passage_only_for_eligible_reference`: a simple reference with an unambiguous interior return to the start buffer fails with the flag enabled and passes the passage gate with it off. A figure-eight or multi-lap reference retains its valid occurrence. Check `--skip-endpoint-checks` independently.
- [ ] Run the focused command. Confirm the old earliest/latest shortcut or unreachable passage gate fails.
- [ ] For multiple valid crossings evaluate forward pairs with configured endpoint/local-shape/pair/length weights, taking crossing direction from the first/last nonzero reference edge in travel order. Prefer direction-consistent observed crossings for that boundary; keep the existing partial-event path when one is unobserved. Break equal scores by closeness to the discovery endpoints then earliest fractional positions. Keep the fast path for a single forward pair and the original-candidate recovery rules. Apply the requested passage gate to final eligible intervals before dedupe. Classify self-intersections, retraced nonadjacent edges, overlapping start/finish buffers, and references that already fail the existing passage predicate as ineligible. Ignore adjacent shared vertices and consecutive duplicate points for the intersection test. Log the skip reason once per reference.
- [ ] Rerun B1–B4, existing crossing/physical-window tests and the baseline replay. Review repeated-lap results and both interpolated ends on Automotodrom.
- [ ] Commit as `score ambiguous shape crossings and enforce eligible passage checks`.

### B5. Validate and report the same final shape

**Interfaces.** Extract `score_shape_window(points, ref_shape, ref_distance_m, resample_count, shape_mode, lat_scale_ref, distance_fn, dtw_window_m) -> tuple[float, float | None]` from discovery. Return global and worst local average. Use the same function in discovery, final shape validation and the debug tool. Keep the current DTW normalization and comparisons. Integrate with B1's `ShapeInterval`.

- [ ] Add `test_final_gate_uses_selected_interval`: fix a passing discovery window and move a boundary to include a known off-course excursion. A separately computed clipped-window envelope or DTW violation must reject it; a raw bracket outside the event interval must not. Force late fallback; assert all resulting distances, scores and gates belong to the fallback. In `test_next_valid_candidate_same_run`, reject the best window at the final gate and accept the next passing window from that run. Require independent labels on overlapping valid references.
- [ ] Run the boundary unittest command; establish that the baseline reports the discovery score or drops the runner-up.
- [ ] Factor scoring and existing envelope predicates once. Validate clipped points against enabled strict/global envelope, DTW, length and final x-track thresholds; evaluate strict windows locally at clipped ends. Preserve existing discovery prefilters and optional settings. For each run retain discovery-pass candidates in stable global-cost order, using original enumeration order on ties. Try subsequent candidates only when the leading one fails final acceptance. Deduplicate accepted occurrences per reference. Log discovery/final metrics separately; the table's DTW field is the final score. Debug comparisons use the same latitude scale as the matcher and distinguish an embedded match from a different reference evaluated on that window.
- [ ] Run focused, integration and manifest commands in the design. Compare interpolated times, final scores, compact/verbose tables, GPX contents and candidate counts. Investigate any lost validated occurrence before release. Sync docs and review the complete delta.
- [ ] Commit as `validate final shape windows before accepting a run winner`.
