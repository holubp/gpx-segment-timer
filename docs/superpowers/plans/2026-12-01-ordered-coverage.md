# Ordered reference coverage and retry evaluation implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Explain skipped, repeated and out-of-order branches, and establish whether ordered coverage can support safer rejection and on-course retry recovery.

**Architecture:** Place checkpoints along each reference and look for them in sequence on the original recorded edges. Expose the result first as an opt-in diagnostic. Calibrate on fixed real and generated intervals before changing discovery or acceptance.

**Tech Stack:** Python 3 standard library geometry, existing GPX loaders, CLI/debug tool and unittest.

**Spec:** [Design, baseline and fixture recipes](../specs/2026-12-01-shape-matching.md), contract C, and [repository requirements](../../../AGENTS.md). C1 is standalone. C2 consumes the event interval and continuity rules from [the boundaries plan](2026-12-01-shape-boundaries.md).

## Global Constraints

- Compare references independently in their absolute geographic positions. Use the same projected meter coordinates as the envelope.
- Sample the reference comparison copy at intervals of at most 8 m, including both ends. Retain the full original recording. Use continuous, forward original-edge positions for the alignment.
- Keep diagnostics off in all presets. Report required radius and unsupported reference distance in meters. Ten meters is a calibration radius for these examples.
- Preserve the original elapsed time and traveled distance, including stalls/backtracks. Whole-segment DTW, envelope weighting and preset thresholds change only through a separately calibrated decision.

## Review Focus

- C1 tests a correct figure-eight and both incorrect orders with the same length and corridor.
- C1 tests multiple stations on one sparse edge, a stationary edge, exact tangency and a zero-length reference.
- C1 tests a skipped branch followed by a valid suffix so the diagnostic locates the missed portion.
- C2 tests a final clipped window, comparable embedded/exported metrics and two independent reference labels.
- C3 tests a valid retry, a lateral excursion, additional complete laps and a genuine repeated reference.

---

## File map

Create `shape_coverage.py` for pure projected-coordinate geometry and `tests/test_shape_coverage.py` for unit and temporary-GPX integration tests. Wire CLI reporting in `gpx-segment-timer.py` and `tools/debug_match_metrics.py`. Add documented examples in `README.md` and the diagnostic contract in `AGENTS.md`. C3 uses generated fixtures and a test-side experiment; its outcome is a short decision record alongside this plan.

### C1. Compute ordered coverage and locate unsupported stations

**Interfaces.** `XY = tuple[float, float]`. `ordered_coverage(stations: Sequence[tuple[float, XY]], recorded_xy: Sequence[XY], radius_m: float) -> CoverageReport` takes ordered (reference meters, point) pairs and one continuous recording interval. The result contains `fits: bool`, `required_radius_m: float | None`, `first_failed_m: float | None`, `longest_failed_m: float`, and the start/end reference meters of the longest failed run (both optional). Define a read-only dataclass. Caller prepares stations once per active reference using `ceil(length_m / 8) + 1` samples and the existing cumulative-distance sampler.

- [ ] Write the named tests with the fixture recipes in the design. Assertions include:
  - `test_branch_order`: `fits` at 10 m is true for A+B and false for B+A and A+A on both geometries. On the fixed figure-eight wrong traversals need about 53.74 m and the twins about 20.00 m (±0.15 m).
  - `test_sparse_edge`: stations at x = 0,25,50,100 on a two-point 0→100 edge pass at radius zero, including with a stationary duplicate; a station at (50,10) passes at radius 10 and fails at 9.99. Empty input or a zero-length reference yields unavailable radius and `fits=False`.
  - `test_local_gap`: reference meter positions 0,8,16,24,32; only the station at 16 is outside the corridor. First failure is 16 m, the unsupported span is 8 m and the suffix matches again.
- [ ] Run `python3 -B -m unittest discover -s tests -p test_shape_coverage.py -v`; verify the missing implementation causes the failure.
- [ ] Intersect each station's closed circle with each straight recorded edge in XY. Consume the earliest feasible fractional position at or beyond the previous one; allow multiple stations on one edge and extra recorded movement between stations. Earliest feasible position leaves every later option available. For the all-stations predicate, stop at the first failure. For localization at the specified radius, on a miss retain the last successful cursor, mark the station unsupported and continue. Assign a station the reference interval halfway to each neighbor, clipped at the endpoints. Sum adjacent unsupported intervals, reporting the earliest longest run on ties. This localization describes this specific forward pass.
- [ ] Binary search the all-stations predicate for the minimum radius with a conservative passing upper bound accurate to 0.01 m. Check zero first; a finite upper bound is the greatest station distance to the first recorded point. Cache projected stations; avoid per-station lists of all edge hits. Run C1 tests and a seeded independent small-input oracle enumerating feasible edge assignments, including paths that cross themselves.
- [ ] Commit as `measure ordered reference coverage on original recording edges`.

### C2. Report metrics in the CLI and the debug tool

**Interfaces.** Both parsers accept `--report-ordered-coverage-m R`, default absent/off. Accept finite R ≥ 0 (zero tests exact coincidence). The main CLI writes one diagnostic per accepted shape occurrence to stderr when explicitly requested, even in quiet mode. The debug script prints one per evaluated shape reference. Include reference, indices, probe radius, required radius, first failure, and longest failed span/endpoints. Use `unavailable` for an undefined metric.

- [ ] Write `test_coverage_report_is_observational`: compare rows and GPX payloads with the flag absent/present, check stderr for each independently matched reference, and confirm the geometry function is never called when off or for marker matches. In `test_debug_matches_report` assert metric equality to the displayed precision on an exported match with fractional endpoints. Include an older bundle without crossing metadata and an alternate reference evaluated on the same recorded interval. Reject negative, NaN and infinite input in both CLIs.
- [ ] Run the C1 command and confirm the new flag/parity assertions fail.
- [ ] Compute diagnostics after final selection, using B1's clipped `shape_interval_points` and the same projection in both consumers. Use the embedded matched time interval when comparing alternate references. Fall back to the labeled raw slice for legacy exports without sufficient event data. Document the flag, default status and units; keep compact output parseable and existing profiles intact. Completions already derive options from `--help`.
- [ ] Replay all 26 validated saved raw windows for comparability with the prototype, then record results separately for the final **event-clipped** intervals. Raw-window measured minimum radii: Automotodrom 3.16–4.84 m, Jinacovice 1.21–2.86 m. On the first MX file, [1837,1980) should reproduce about 4.82/37.47/52.31 m for shortened-2/shortened-1/full (±0.15 m with the design's station spacing). Explain clipping differences. Check the second MX file, the unrepresented combination and all diagnostic-on/off outputs. Time checks both with diagnostics off and on, including a long reference with many missed stations.
- [ ] Commit as `report ordered coverage for final shape matches`, including docs and tests.

### C3. Evaluate enforcement and retries on independently labeled traversals

**Files and interfaces.** Add `tests/tools/evaluate_shape_recovery.py` consuming C1, existing shape scores and B1 event geometry. CLI `python3 tests/tools/evaluate_shape_recovery.py --generated` writes one row per (fixture, reference, policy) with expected/actual eligibility, candidate count, length ratio, elapsed time, ordinary DTW result, ordered radius, and repeated directed visits. Keep this experiment outside the production matcher. Record results in `docs/superpowers/plans/2026-12-01-shape-calibration-results.md` during execution.

- [ ] In `tests/test_shape_coverage.py` add `test_retry_policy_controls`. Generate the 200 m reference and 40 m retreat, an 80 m extra lateral detour, a stop with duplicate points, 1× and 2× circuit references and a 3-lap recording. Assert for the trial: recover one genuine retry with its full approximately 280 m distance and original event time; reject the lateral excursion and 2 laps as one 1× window; preserve valid single laps and 2× matches, including overlap across references. Repeat fixtures with timed 1/5/10/20 Hz and irregular sampling.
- [ ] Run the test against today's gates. Record which cases fail at discovery and which still fail after widening the candidate window. Use positive and negative windows chosen by fixture construction, independent of production winners.
- [ ] In the trial, compare (a) current gates, (b) an additional final ordered test at 10 m, and (c) retry recovery. For (c), enumerate directed crossing pairs within one continuous part, apply the 0.8 length floor, current corridor checks and ordered coverage. Try it only for uncovered occurrences. Count directed start/finish passes relative to those in the reference, coalescing a continuous visit and excluding a mere transverse intersection elsewhere. Reject an interval containing an additional completed traversal. Measure ordinary DTW on every trial window and explicitly record each would-be override. Track the number of crossing pairs and runtime on dense and circuit recordings before proposing a production search. For loops entirely inside the tolerance, report the geometric ambiguity.
- [ ] Run the generated evaluation and both MX replays, then check the 5 public and 21 private validated occurrences as regression data. These recordings informed the design. Reserve a separate set of generated paths, with off-center crossings, reversed branch order and uneven speeds fixed before tuning, for a blind check. Compare the same original occurrences at their configured presets. Report false positives, false negatives, missed spans, thresholds, runtime, and which additional device-rate data would discriminate noise from sample density. Record decisions separately on (1) opt-in coverage rejection and its radius/span tolerance, (2) retry-specific discovery/scoring and (3) a physically measured local DTW window. For (3), compare runs of horizontal/vertical warping steps against actual reference-distance progress and retest noisy 2 km+ tracks before proposing thresholds.
- [ ] Commit the evaluation harness, tests and decision record as `evaluate ordered coverage and retry recovery on known traversals`. Promote a production rejection or recovery policy only after review of that evidence. The report-only feature can ship independently.
