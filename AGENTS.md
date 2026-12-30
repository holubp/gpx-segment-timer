# Repository Guidelines

## Project Structure & Module Organization
- `gpx-segment-timer.py` is the primary CLI script.
- `segments/` holds reference GPX segment files used for matching.
- `example.gpx` is the public sample recorded track.
- Private sample tracks (like `20250904_1852.gpx`) live under `tests/data/real_world/private/` and must not be committed.
- Additional variants like `gpx-segment-timer_*` are experimental snapshots.
- `tests/` contains the manifest-driven test framework (runner, fixtures, and generators).

## Build, Test, and Development Commands
- `python3 gpx-segment-timer.py -r example.gpx -f segments` runs a basic match against bundled data.
- `python3 gpx-segment-timer.py -r <track.gpx> -f segments --export-gpx` exports matched segments for inspection.
- `python3 tools/debug_match_metrics.py <match.gpx> --ref-segment segments/<segment.gpx>` inspects metrics for an exported match GPX.
- `python3 tests/run_tests.py` runs the manifest-driven regression suite.
- `python3 tests/run_tests.py --suite public|private|synthetic` runs a subset of cases.
- `python3 tests/run_tests.py --case <case-id>` runs one case.
- `python3 tests/run_tests.py --update-expected` refreshes expected outputs from the current binary.
- `python3 tests/tools/generate_synthetic_data.py --segments segments --output tests/data/synthetic --expected tests/expected/synthetic` generates synthetic fixtures.
- `pip install gpxpy fastdtw openpyxl` installs required dependencies for GPX parsing, DTW, and XLSX output.

## Coding Style & Naming Conventions
- Follow Python 3, 4-space indentation, and `snake_case` for functions and variables.
- Keep CLI flags consistent with existing long/short option patterns in `gpx-segment-timer.py`.
- Prefer standard library modules first; external deps should be documented in `README.md` if added.

## Design
- Provide a Python CLI that measures elapsed times for reference GPX segments against a recorded track.
- Functionality requirements:
  - Must work with different sampling frequencies across recorded GPX (1Hz, 5Hz, 10Hz, 20Hz, dynamic frequency) and with a different number of points than the reference segment.
  - Must work in presence of:
    - Self-intersecting reference segments.
    - Segments with multiple repetitions of the same track parts (e.g., 3x circuit as reference should only match when the recording passes it 3x).
    - Segments with very close start and end points (e.g., circuit races).
    - Overlapping segments (one reference segment can fully or partially overlap another; both must match if present).
  - Must work on recorded tracks where:
    - The same track points may be reused in different segments (matching one does not preclude matching another).
    - One reference segment can match multiple times in the same recording.
  - Matching must be based on:
    - Start line anchored at the first point, perpendicular to the vector between the first two reference points.
    - Finish line anchored at the last point, perpendicular to the vector between the last two reference points.
    - Start/finish lines are finite segments; default total line length is 8m (tunable via CLI) to reflect typical GPS accuracy.
    - Automatic marker-based modes when a reference GPX defines start/finish markers:
      - Point mode: named points `start` and `finish` define virtual circles (default radius 10m; per-role radii tunable), start is leaving start circle, finish is entering finish circle.
      - Line mode: named lines `start` and `finish` (2 points each) define explicit crossing boundaries.
      - Hybrid mode: both point and line markers present; both constraints are applied.
      - Trap points: named points `trap*` create additional consecutive subsegments (`start->trap1`, `trap1->trap2`, ..., `trapN->finish`) in addition to the full `start->finish`.
      - Circle traps use one shared midpoint event per complete visit: interpolate entry and exit, average their coordinates and timestamps. This is the chord midpoint, not closest approach or half the sample count. Support many/one/no inside samples and tangent contact (coincident entry/exit); reject incomplete trap visits. Start stays start-circle exit and finish stays finish-circle entry.
      - Preserve original temporal brackets and along-track position for trap timing/distance, including curved passages whose chord midpoint lies off the recording. Missing timestamps use a half-distance mapping without fabricated time. Export trap entry/midpoint/exit and original entry/exit brackets. Deduplicate each named subsegment independently using event positions, so full matches or shared raw brackets cannot suppress distinct trap subsegments.
      - If any start/finish marker hints exist in a reference file, shape-based matching for that file is disabled.
      - Other named points/lines in markerized references are ignored and emitted as warnings.
    - Shape of the reference segment (including repeated/self-intersecting cases), evaluated in a translation-invariant representation but bounded by spatial proximity limits.
    - Length of the reference segment.
    - Start/finish crossing detection with interpolation between the two recorded points that bracket the line; output must identify interpolated points and bracketing indices.
    - Start/finish matching that remains correct when the rider lingers around the start/finish area before/after the segment; use shape + line crossings, not local random walk.
    - Robustness to localized chaos (e.g., a rider falls or stops mid-segment, producing a dense point cloud); boundaries should still be determined by shape + line crossings with interpolation.
    - Start/finish crossing disambiguation using local shape matching near the crossings so that lines intersecting multiple times pick the shape-consistent crossing.
    - Endpoint deviation checks by default; `--skip-endpoint-checks` allows keeping matches even when endpoint diffs exceed the margin.
  - Consider GPS variations/inaccuracies:
    - Support normal GPS recordings as primary input; RTK GPX should also work (possibly with gaps).
    - Translation tolerance: shape matching should be translation-invariant while still enforcing spatial proximity limits so identical shapes in different locations do not match.
    - Typical GPS errors are +-4m; extreme errors can be up to +-12m.
  - Must be computationally efficient for large recordings and many segments:
    - Use coarse pruning before fine-grained matching.
    - Recognize that one recorded segment can match multiple reference segments.
- Emphasize robustness to uneven sampling, repeated laps, and self-intersections.
- Favor tunable thresholds (DTW, candidate margins, endpoint windows) to adapt to different track qualities.
  - Self-tuning is preferred and manual tuning should be only used when the automatic tuning fails; if manual tuning is needed, provide guidance based on the recorded GPX and reference segments.
- Support inspectability via optional GPX exports and candidate dumps.
- Keep outputs usable for quick review (stdout) and structured export (CSV/XLSX).

## Architecture
- Python CLI (`gpx-segment-timer.py`) that loads recorded/segment GPX data.
  - Can remain a single file or be decomposed later for maintainability.
- Pipeline: coarse candidate selection (distance + bounding boxes or other heuristics), DTW-based refinement, iterative boundary search, and endpoint anchoring with interpolation based on segment shape and length.
- Coarse gating uses multiple spatial filters: start/end candidate bboxes, overall bbox (derived from `--bbox-margin * 3.33`), rhomboid overlap, envelope distance, and optional x-track p95 filters.
- Matching is translation-tolerant but bounded: shape matching is translation-invariant while enforcing spatial proximity limits (GPS error bounds).
- Start/finish crossings are detected within the shape-matched window to avoid false matches when lingering around start/finish.
- Reference mode is auto-selected per GPX file:
  - `shape` when no start/finish markers are present.
  - `point` / `line` / `hybrid` when marker definitions are present.
- Marker-mode references bypass DTW shape discovery and use marker crossing logic directly (with optional trap-derived subsegments).
- Optional single-passage validation to reject re-entries on reference segments without repetitions/self-intersections (off by default; only on user request and only when references satisfy requirements).
- Output stage formats results to stdout/CSV/XLSX and optionally exports matched/candidate GPX files.
  - Default stdout output must remain useful without `-v`/`--verbose`; verbose/debug modes may add diagnostic columns and logs, but should not be required to see matched segments.
  - Statistics include:
    - Report `Time (s)` to 0.001s. Keep at least two decimal places in stdout and CSV, and store numeric seconds in XLSX.
    - Length precision to 0.1m.
    - Start/end indices and coordinates; if interpolation was used, include bracketing indices, interpolated coordinates, and indication that interpolation was used.
    - Relevant deviation metrics (shape/length).
- GPX exports include:
    - Recorded track slice (matched window).
    - Reference segment.
    - Start and finish lines as separate tracks (two points each), matching the configured line length.
    - Start/finish crossing points, marking interpolated points and the bracketing points.
- Configuration is driven by CLI flags; defaults favor general-purpose matching on common GPX tracks.
  - Candidate endpoint margin is set by `--candidate-endpoint-margin-m` (negative uses `--gps-error-m`).
  - Default strict envelope + DTW window settings come from `--matching-preset normal` (tight/loose available). Keep `standard` as an equivalent legacy alias, including explicit CLI overrides; use `normal` in new examples and retain compatibility tests for `standard`.
  - Profiles live in `apply_matching_preset()` in `gpx-segment-timer.py`. Derive `normal-widetrack` from `normal`, changing only `envelope_max_m` to 10.0; preserve explicit CLI overrides and test equivalence of all other defaults.
  - Preserve the full original recording for boundaries, timing and exports; resample only comparison copies, with bounded per-reference caches retaining fractional original-index mappings. Do not globally downsample.
  - Endpoint refinement windows are independent left/right distance bounds (`--endpoint-window-start/end`, default 10 m). Iterative refinement windows are also meters (float), default 50 m for tight/normal/normal-widetrack/none and 200 m for loose/loosest. A zero radius selects the same along-track position. Never mirror one side's sample count onto the other side.
  - Local endpoint shape context spans 10% of reference distance; crossing context spans `--crossing-shape-window-frac` of reference distance. Select physical intervals before creating comparison samples. Keep whole-segment DTW/window normalization and envelope weighting unchanged in this first stage.
  - Initial crossing windows use actual local timestamps (`--crossing-edge-window-s`, default 1 s), testing interpolated event times while retaining bracketing samples. Missing/reversed bracket timestamps fall back to the independent meter cap; do not convert seconds through a global median interval.
  - Circle marker modes must detect segment-circle intersections with both endpoints outside, order events by fractional sample position, merge continuous visits and reject re-entry. Tangency alone is not an ordinary start/finish visit; trap tangency is a zero-length visit. Preserve start-exit/finish-entry timing; closest-approach timing requires a separate approved change. Measure marker distance between interpolated events, retain their original brackets in exported slices, and account for the omitted circle radii in the point-mode minimum-length gate. Preserve the explicitly selected physical context length even when its comparison sample chords collapse on repeated geometry.
  - Crossing search expansion defaults to ratio-based growth (`--crossing-expand-mode ratio`) with an along-track distance cap (`--crossing-window-max`, meters; tight/normal/normal-widetrack/none 20.0, loose 100.0, loosest 200.0). Never interpret this flag as raw recorded points or convert it by Hz alone. Keep the public automotodrom finish-crossing regression when tuning these defaults; 20 m is too small for its loose-profile refinement.
  - Apply the crossing distance cap to initial, expanded, and fallback shape-mode searches. Include bracketing samples outside the limit only when the interpolated crossing remains within it; use cumulative recorded distance and explicit start/finish boundary indices, including when their coordinates coincide.
  - Refinement must not discard original same-reference DTW crossing events: restore the original candidate only when its observed ends strictly contain the refined observed ends, within the same caps and endpoint margins. Require forward fractional-sample order; use original sample boundaries only for unobserved ends. Do not widen caps or share/relabel candidate pools to recover missing events.
  - Keep the debug tool's crossing cap consistent with the matcher. Log meter limits with an explicit `_m` key; do not reinterpret old point-based log values as meters.

- For shape discovery, a crossing can add its outer bracketing fix even when the inner fix is already in the endpoint box. Use interpolated distance for discovery. Apply the crossing cap from the outer bracket or a nearer in-box fix on the same edge. For final acceptance, keep both original and refined windows available when either fails a final gate. Evaluate passage edge fractions and the halfway position in along-track meters.

## Testing Guidelines
- The test framework is driven by `tests/manifest.json` and executed via `tests/run_tests.py`.
- Data layout:
  - Public real-world inputs: `tests/data/real_world/public/`.
  - Private real-world inputs: `tests/data/real_world/private/` (gitignored).
  - Expected outputs (public): `tests/expected/real_world/public/`.
  - Expected outputs (private): `tests/expected/real_world/private/` (gitignored).
  - Synthetic fixtures: `tests/data/synthetic/` + `tests/expected/synthetic/`.
- Real-world tests:
  - Run against recorded GPX + `segments/` with fixed CLI args.
  - Compare stdout summary tables, exported match GPX files, exported unmatched GPX files, and normalized `-v` trace logs.
  - Differences within tolerances are reported as “soft” mismatches; larger diffs are failures.
- Synthetic tests:
  - Generated from reference segments with controlled perturbations (noise, detours, lingering, start/end variations, envelope shifts).
  - Expected matches are recorded in `expected.json`; comparisons allow index tolerances.
- Use `--update-expected` to refresh baselines after intentional algorithm changes.
- Keep the synthetic dataset count reasonable so the full test run remains practical after updates.
- Run `python3 -m unittest discover -s tests -p 'test_*.py'` for focused regression tests, including crossing-window checks at 1/10/20 Hz, uneven sampling, and interpolation across gaps. Geometry tests execute the production functions without requiring optional GPX/DTW imports. End-to-end CLI tests require the documented CLI dependencies and verify timing and GPX exports, including matches ending at the final recording point.
- When adjusting matching logic, update expected results and verify DTW thresholds (or other thresholds if other methods are introduced) and endpoint deviations remain reasonable.


## Secure Development

- Treat recorded and reference GPX files, marker names, filenames and imported debug logs as untrusted input. Trace each new use from the reader to the operation it controls. Keep file contents as data and use argument lists with `shell=False` when invoking external tools.
- Use an XML parser configuration that disables DTD processing, entity expansion and external resource resolution. Check the behavior of each supported parser backend. Reading a GPX file must never require fetching a URL or reading a file named inside the XML. Use an XML serializer for exported names and descriptions.
- Validate coordinates, counts and thresholds before allocating comparison arrays or starting DTW. Check finite values, geographic ranges and documented option sentinels explicitly. Bound input-driven expansion of candidates and diagnostic exports. If a limit is reached, report it clearly so a partial analysis cannot be mistaken for a complete result.
- Honor output paths explicitly chosen on the command line. When deriving additional filenames from segment or trap names, produce a single safe path component and keep the write inside the selected output directory, including when symlinks are present. Handle derived-name collisions without overwriting an unrelated file. Use securely created temporary files for partial writes.
- Encode text for its destination. Write untrusted labels as literal text cells in XLSX and neutralize formula-like text fields in spreadsheet-facing CSV, including after leading whitespace. CSV quoting alone does not prevent formula evaluation. Preserve numeric distances and times as numbers. Escape control characters in names printed to terminals or logs.
- Keep processing local by default. Use synthetic coordinates in public security regressions and keep credentials, private recordings and their derived traces out of published artifacts. When adding or upgrading a dependency, verify its source and review advisories relevant to the versions and features used.
- For changes to a parser, exporter or command invocation, test the security boundary through the affected entry point. Use a harmless fixture and assert the observable result, such as a label stored as text or an outside file left untouched. Include a valid-input control and record the checks performed in the change review.

## Data Privacy
- Treat GPX files as sensitive location data; avoid committing personal tracks to the repository.
- If sharing outputs, scrub filenames or coordinates as needed and prefer small, anonymized samples.
- Private test fixtures must live under `tests/data/real_world/private/` and `tests/expected/real_world/private/` (gitignored).

## Release & Versioning
- Major versions: redesigns or fundamental updates.
- Minor versions: small or singular new features, optionally bundled with bugfixes.
- Patch versions: bugfix-only releases.

## Commit & Pull Request Guidelines
- Commit history uses short, descriptive, lowercase messages (e.g., "reworked docs", "more robust segment detection").
- PRs should include a concise summary, the exact command(s) used for verification, and sample output if behavior changes.
- If new flags or outputs are added, update `README.md` with usage and examples.
- After code changes are finalized and approved/reviewed, documentation must be synchronized in the same delivery (at minimum `README.md`, and `AGENTS.md` when behavior/spec changes).
- New versions must be tested on reference data and verified that it does not compromise performance 

## Configuration & Data Tips
- GPX inputs can contain multiple tracks and segments. Shape matching and unmatched exports preserve explicit recording breaks while reporting global sample indices. Marker mode retains flattened recording semantics.
- Use `--dump-candidates-gpx` to debug candidate selection and `--export-gpx` to inspect matches visually.

## Shape interval measurements

- Measure shape-mode distance and duration between the chosen crossing events.
  Use the selected sample for each missing crossing. Keep the original crossing
  brackets in the GPX export. Recalculate metrics whenever fallback changes the interval.
- Include the recording's terminal sample in shape discovery. A finite line
  crossing may seed discovery between sparse fixes. Compare ambiguous crossings
  in forward order. Apply single passage only to eligible references.
- Apply final envelope and DTW checks to the event-clipped interval. Preserve
  candidate ordering on ties and try the next passing discovery candidate when
  final validation fails. Report discovery and final DTW scores separately.
- Keep ordered reference coverage reporting opt-in and observational. Evaluate
  each reference independently on the actual matched interval.
- The discovery DTW window threshold remains active as configured. Requiring
  the same local threshold again after refinement is opt-in because it rejects
  a manually validated loose-profile Automotodrom match.
