# Shape matching and performance design for review

Baseline `80c950a`. Read the Design, Architecture and Testing Guidelines in [AGENTS.md](../../../AGENTS.md). This brief records proposed changes and the experiments behind them. The implementation sequence is:

1. [Exact performance improvements](../plans/2026-12-01-shape-performance.md). Ship independently. Compare the same inputs and settings with the baseline.
2. [Shape boundaries and final acceptance](../plans/2026-12-01-shape-boundaries.md). Correct the measured interval, preserve discontinuities, improve discovery and validate the interval actually reported.
3. [Ordered coverage and retry evaluation](../plans/2026-12-01-ordered-coverage.md). The geometry can be developed independently. Integrate with final intervals from plan 2. First release is diagnostic. Decide about enforcement and retry recovery from the calibration results.

## Contracts

- **P**. Preserve outputs, original sampling, arithmetic at thresholds, match ordering and tie-breaking for speed improvements. Measure performance independently of behavior changes.
- **B**. A shape match represents forward travel between interpolated events, or the selected first/last sample for each unobserved event. The exported recording includes original bracketing points. The scored interval, distance and duration describe the same traversal. Missing clocks can yield an unavailable duration.
- **D**. Explicit breaks between recorded GPX tracks or track segments bound shape discovery, refinement and recovery. This changes the current flattening rule for shape evidence. Keep global sample indices for reporting. A sparse continuous edge may bracket a crossing, including at the recording end. Report unusually long in-segment edges as evidence for review without inventing a frequency cutoff.
- **A**. Evaluate references independently. Score ambiguous crossing choices in order, keep same-reference candidates available after a failed final gate, and enforce the optional single-passage check only for eligible shapes. A reference can require returning through an intersection or completing multiple laps.
- **C**. Use directed, ordered *reference-to-recording* coverage alongside the existing recording-to-reference envelope. Diagnostic mode has no effect on eligibility. A repeated loop, skipped shortcut or wrong visit order can share the correct length and corridor. A valid retry can add distance and time.
- **Policy decisions after calibration**. Enabling ordered rejection in a preset, admitting candidates through a retry-specific policy, changing DTW normalization/window weighting, and adopting a different DTW backend are distinct decisions. The first release requires none of these. Keep whole-segment DTW parameters and preset inheritance compatible.

## Reproducible probes

Use generated GPX in temporary directories, at latitude 48°, with east/north offsets converted by 111320 m per degree and longitude scaled by cos(latitude). This reproduces the slight difference between nominal and matcher haversine lengths. Use one-second timestamp increments unless testing the same motion at different rates. Preserve the default GPX namespace.

| Probe | Geometry and oracle |
|---|---|
| Straight | East from 0 to 200 m in 5 m steps. Start the recording at −5 m and append 350 m after the finish. Baseline reports 354.60 m. Expected event distance is 199.78 m regardless of the following fix. |
| Sparse | Exact reference/recording at 0,40,…,200 m, then repeat with a 240 m trailing fix. Both runs must match with the same events. Another recording uses −20,20,100,180,220 m and crosses both lines between outside samples. |
| Break | Record −5,0,…,20 m and 180,185,…,205 m in two distinct track segments. The old CLI reports a match with DTW 0.00. A single continuous control with the same coordinates exercises the distinct sparse-edge policy. |
| Figure-eight | Lead from (−95,0) to (0,0) in 5 m steps. For each sign + then −, trace (sign × 25 × (1−cos t), 65 × sin t), 60 equal steps per revolution. Exit east from 5 to 95 m in 5 m steps. Add −115,−105 and 105,115 m outside the recorded ends. Test A+B, B+A and A+A. The latter two pass loose on the baseline. |
| Nearby twins | Same approach/exit, two centers at x = ±10 m. From origin move to (x,0) in three steps, trace (x + 12 sin t, 55(1−cos t)) in 40 steps, then retrace the connector. A+A passes normal with global DTW 0.34 despite omitting B. |
| Retry | On the 200 m straight ride 0→100→60→200 m in 5 m steps, padded at −15 and 215 m. Detection time/distance must include the 40 m retreat and the 40 m recovery if the retry policy is adopted. A 40 m lateral excursion of the same additional length is the negative control. |

## Baseline and release checks

Before edits, record HEAD, interpreter, FastDTW implementation and reference filenames. Use the same files in both runs, including local references when available. Run from the repository root:

```sh
python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 -B tests/run_tests.py --keep-temp --trace-diff
```

Save the resulting `tests/.tmp/` case outputs in a fresh private temporary directory **before** the next run. The runner replaces each case directory. Retain the exit status and fixture availability. Compare raw rows and normalized traces, filenames and parsed GPX tracks/points/timestamps with the fresh baseline. Use repository trace normalization only for timestamps/paths and inspect other differences. Check the real cases against the manually validated expectations as well. A soft match or equal count alone is insufficient. Verify both exported match bundles and the unmatched GPX.

Known baseline: 5 public Automotodrom rows (loose), 21 private Jinacovice rows (normal/standard). The three positive synthetic cases have empty expected stdout files and historically report extra rows (noise 11, linger 4, detour 6 at this revision). Shift has zero. Record the baseline failures separately and compare actual before/after rows. Keep original fixtures and expectations intact. Corrected distance fields require independent event-to-event calculations before accepting an intentional diff. Every added/lost occurrence or changed crossing needs its own explanation. Missing private inputs are an unverified check.

For local MX calibration use both recordings in `tuning-needed/` with the three Vranov references, loose and normal-widetrack. On the first recording the loose baseline assigns all three labels to [1837,1980). Compare assignments by reference and occurrence. Two other reported laps used a combination of shortcuts absent from the three references. Include an “unrepresented route” outcome.

Keep private inputs, per-occurrence traces and exports local. Each plan's checkboxes are its implementation ledger. Before release, run the focused suite, manifest, diff inspection and one independent integration review for the combined code change. No push is part of these plans.
