"""Measure repeated CLI runs on a fixed GPX workload."""
import argparse
import resource
import statistics
import subprocess
import sys
import time

import fastdtw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--script', default='gpx-segment-timer.py')
    parser.add_argument('-r', required=True)
    parser.add_argument('-f', required=True)
    parser.add_argument('--matching-preset', default='normal')
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')
    wall, cpu = [], []
    expected = None
    for _ in range(args.repeat):
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = time.monotonic()
        result = subprocess.run(
            [sys.executable, '-B', args.script, '-r', args.r, '-f', args.f,
             '--matching-preset', args.matching_preset], capture_output=True, check=True)
        wall.append(time.monotonic() - started)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu.append((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime))
        if expected is not None and result.stdout != expected:
            raise RuntimeError('Repeated runs produced different stdout')
        expected = result.stdout
    rows = sum(line.startswith(b'match') for line in expected.splitlines())
    print(f'Python {sys.version.split()[0]}, {fastdtw.fastdtw.__module__}, {rows} matches')
    print(f'Median elapsed {statistics.median(wall):.2f}s, CPU {statistics.median(cpu):.2f}s')


if __name__ == '__main__':
    main()
