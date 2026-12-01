# Shape matching calibration

The baseline is `80c950a`. The performance-only snapshot through
`5f01784` reproduced byte-identical stdout and GPX exports and identical
normalized verbose traces across the two real cases and four synthetic
cases from the manifest.

The same-device performance-only Automotodrom median fell from 50.13
to 23.72 CPU seconds (three runs per revision). A single private run
fell from 118.16 to 89.70 CPU seconds. Both used Python FastDTW.

## Ordered coverage

Maximum checkpoint spacing was 8 m. The required radius below is the
smallest passing radius rounded up to within 0.01 m. The comparison uses
absolute positions and preserves original recorded edges.

| Validated recording | Occurrences | Raw bracket-inclusive radius | Event-clipped radius |
|---|---:|---:|---:|
| Automotodrom | 5 | 3.164–4.849 m | 3.165–4.845 m |
| Jinacovice | 21 | 1.213–2.860 m | 1.214–2.861 m |

| MX reference | Required radius on a shared test lap | Longest missed span at 10 m |
|---|---:|---:|
| Complete | 52.31 m | 119.56 m |
| Shortened 1 | 37.47 m | 103.55 m |
| Shortened 2 | 4.82 m | 0 m |

On the two MX recordings, ordered coverage at 10 m accepted 6 of 13 and
14 of 32 loose-profile windows. All 6 and 14 normal-widetrack windows
passed. These are counts of existing candidate labels. A route using a
combination of shortcuts missing from the reference set can remain
unrepresented. Two such recorded laps needed at least 14.06 m and
14.80 m against their closest ordered reference. Passing the checkpoint diagnostic alone does not establish
a correct label.

## Retry trial

Run `python3 -B tests/tools/evaluate_shape_recovery.py --generated` from
the repository root. The program evaluates independently labeled windows
and enumerates their observed boundary pairs. Sampling rates are 1, 5, 10
and 20 Hz plus uneven subdivisions of the same piecewise-linear path.
This isolates sampling density from device noise and filtering.

The 40 m retreat sample has 279.69 m of traveled distance and length
ratio 1.40. Its required coverage radius is 0 m. The legacy length
discovery window and local DTW score reject it. The trial accepts it with
its full distance and original duration. A matching-length 40 m lateral
excursion also has full ordered coverage. It fails the recorded-to-reference
corridor. A two-lap recording has full coverage of a one-lap reference.
Directed repeat counts distinguish the two cases in the synthetic circuit
and retain the overlapping valid single- and double-lap intervals in the
three-lap control.

## Policy from this evidence

- Keep ordered coverage report-only. The sample supports evaluating an
  opt-in rejection rule with a failed-span tolerance. Collect independently
  labeled wide-track, repeated-lap and noisy long-course cases before
  choosing that tolerance.
- Keep retry recovery experimental. Counting directed starts worked on
  these fixtures. On real overlapping courses, qualify an additional
  traversal with start and finish events and require progress consistent
  with the reference. Validate sensitivity to drift and measure pair
  counts before enabling any new discovery path.
- Keep the local DTW metric and discovery thresholds. An Automotodrom
  occurrence accepted at discovery has a verified clipped local maximum
  of 18.85 against loose threshold 15. Final local rejection is therefore
  opt-in. Before proposing defaults that apply at both stages, evaluate a
  window based on actual reference-distance progress and retest longer
  tracks, especially parallel recordings from different devices.
