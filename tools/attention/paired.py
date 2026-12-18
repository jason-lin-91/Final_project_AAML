#!/usr/bin/env python3
"""Balance position and predecessor across four Mac binaries from experiments.py."""
import argparse
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import verify as v

BASE = "FIXED-LUT-TAIL"
SUFFIX = ["", "-LAYOUT", "-NORM", "-LAYOUT-NORM"]
ORDER = [[(i+j) % 4 for j in (0, 1, 3, 2)] for i in range(4)]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--record', type=Path, help='new raw log. Without this, replay archived data')
    args = cli.parse_args()
    plan = [row for row in ORDER] + ORDER[::-1] + ORDER[2:] + ORDER[:2]
    tasks = [(r, i) for r, row in enumerate(plan) for i in row]
    path = args.record or v.HERE/'evidence/v2/paired.log'
    names = [BASE + s for s in SUFFIX]
    if args.record:
        v.check_inputs()
        bins = [v.BUILD/('timing-' + n) for n in names]
        hashes = [v.digest(b) for b in bins]
        with path.open('x') as f:
            for i, (n, sha) in enumerate(zip(names, hashes)):
                print(n, sha, file=f)
            for r, i in tasks:
                print(f'ROUND {r} {names[i]}', file=f)
                v.checker(v.run([bins[i], v.MODEL], f))
        v.check([v.digest(b) for b in bins] == hashes, 'binary changed')
        v.check_inputs()
    blocks = path.read_text().split('ROUND ')[1:]
    v.check(len(blocks) == len(tasks), 'incomplete run')
    totals = [[] for _ in names]
    for (r, i), block in zip(tasks, blocks):
        v.check(block.splitlines()[0] == f'{r} {names[i]}', 'order')
        v.checker(block)
        calls = re.findall(r'^HOST_INVOKE_US (\d+) (\d+)$', block, re.M)
        v.check([int(k) for k,_ in calls] == list(range(5)), 'sample order')
        totals[i].append(sum(int(t) for _, t in calls))
    for i, row in enumerate(totals):
        print(names[i], 'median_us', statistics.median(row))
        for j in ([0] if i in (1, 2) else [0, 1, 2] if i == 3 else []):
            reductions = [100*(1-x/y) for x, y in zip(row, totals[j])]
            print('  vs', names[j], 'wins', sum(x > 0 for x in reductions), 'of', len(row),
                  'median_reduction_pct', round(statistics.median(reductions), 3),
                  'range', round(min(reductions), 3), round(max(reductions), 3))


if __name__ == '__main__':
    main()
