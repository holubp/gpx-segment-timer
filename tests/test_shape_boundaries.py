"""Shape-mode boundary regressions through the CLI."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def gpx(parts):
    segments = []
    for part in parts:
        points = ''.join(f'<trkpt lat="0" lon="{x / 111320}"/>'
                         for x in part)
        segments.append(f'<trkseg>{points}</trkseg>')
    return '<gpx version="1.1" creator="test"><trk>' + ''.join(segments) + '</trk></gpx>'


def match(parts, reference=range(0, 201, 5), *options):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        refs = root / 'refs'
        refs.mkdir()
        (refs / 'straight.gpx').write_text(gpx([reference]))
        recorded = root / 'recorded.gpx'
        recorded.write_text(gpx(parts))
        run = subprocess.run([sys.executable, '-B', str(ROOT / 'gpx-segment-timer.py'),
                              '-r', str(recorded), '-f', str(refs), *options],
                             capture_output=True, text=True, check=True)
    return [line.split() for line in run.stdout.splitlines() if line.startswith('match')]


class ShapeBoundaryTests(unittest.TestCase):
    def test_distant_fix_does_not_inflate_distance(self):
        rows = match([[-5, *range(0, 201, 5), 350]])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][3], '199.78')
