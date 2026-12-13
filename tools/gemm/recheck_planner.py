#!/usr/bin/env python3
"""Recompute the four-way planner comparison from archived logs, without executables."""
import argparse
from collections import Counter
import csv
import gzip
import io
import json
from pathlib import Path
import re
from statistics import median


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main(root):
    folder, pc = root/'planner', root/'mock-pc'
    setup = json.loads((folder/'setup.json').read_text())
    names = ['pure', 'fast64', 'wide', 'wide_planner']
    check((setup['configs'], setup['rounds'], setup['warmup']) == (names, 12, 1), 'setup')
    for role in ['pure', 'candidate']:
        build = (pc/(role+'-build.log')).read_text().splitlines()
        check(build[-2:] == ['binary_sha256='+setup[role], setup[role+'_build']], role+' digest')
    with gzip.open(folder/'raw.txt.gz', 'rt') as f:
        parts = re.split(r'^=== ([^\n]+) ===\n', f.read(), flags=re.M)
    files = dict(zip(parts[1::2], parts[2::2]))
    check(len(files) == len(parts[1::2]) == 104, 'missing/duplicate raw records')
    with (folder/'rounds.csv').open() as f:
        rows = list(csv.DictReader(f))
    order = [r['config'] for r in rows[4:]]
    check(len(rows) == 52 and all(int(r['iteration']) == i//4 for i, r in enumerate(rows)),
          'round order')
    check(all(Counter(order[i::4]) == Counter(names*3) for i in range(4)), 'position balance')
    pairs = Counter((order[i-1], name) for i, name in enumerate(order) if i % 4)
    check(pairs == {(a,b): 3 for a in names for b in names if a != b}, 'within-round pairs')
    times = {}
    for r in rows:
        i, name = int(r['iteration']), r['config']
        tag = f'{i}-{name}'
        check((i, name) not in times and name in names, tag)
        data = list(csv.DictReader(io.StringIO(files[tag+'-host.csv'])))
        check([(int(x['sample']), int(x['op'])) for x in data] ==
              [divmod(j, 358) for j in range(1790)], tag+' operator order')
        total = 0
        for kind, count, field in [('FULLY_CONNECTED',250,'fc_ns'), ('BATCH_MATMUL',80,'bmm_ns')]:
            group = [int(x['host_ns']) for x in data if x['kind'] == kind]
            check(len(group) == count and sum(group) == int(r[field]), tag+' '+kind)
            total += sum(group)
        check(total == int(r['gemm_ns']) and sum(int(x['host_ns']) for x in data)
              == int(r['ops_ns']), tag+' time')
        log = files[tag+'.log']
        check('Total PASS: 5\nTotal FAIL: 0' in log and
              re.findall(r'^TRACE_OK sample=(\d+) ops=358$', log, re.M) == list('01234') and
              re.findall(r'^config=(\S+) cases=5 ', log, re.M) == [name], tag+' checks')
        counts = re.findall('^GEMM .*$', log, re.M)
        baseline = 'wide' if name == 'wide_planner' else name
        expected = re.findall('^GEMM .*$', (pc/(baseline+'.log')).read_text(), re.M)[:5]
        check(counts == expected and len(counts) == (0 if name == 'pure' else 5), tag+' dispatch')
        if baseline == 'wide':
            check(all(' lane_jobs=896 ' in line for line in counts), tag+' SIMD')
        times[i, name] = total
    print('PASS 52 runs including warmup, 1790 operators and 330 GEMMs per run, dispatch and round order')
    samples = {n: [times[i,n] for i in range(1,13)] for n in names}
    with (folder/'summary.csv').open() as f:
        summary = list(csv.DictReader(f))
    check([x['config'] for x in summary] == names, 'summary configs')
    for row in summary:
        name = row['config']
        t = median(samples[name])
        ratio = median(samples['pure'])/t
        check(t == float(row['gemm_ns']) and round(ratio,4) == float(row['host_gemm_ratio']), name)
        print(f'{name} {t/1e6:.6f} ms, {ratio:.4f}x pure')
    for old, new in [('fast64','wide'), ('wide','wide_planner')]:
        pairs = [a/b for a,b in zip(samples[old], samples[new])]
        print(f'{new} vs {old}: median ratio {median(samples[old])/median(samples[new]):.5f}, '
              f'paired median {median(pairs):.5f}, range {min(pairs):.5f}..{max(pairs):.5f}, '
              f'wins {sum(p > 1 for p in pairs)}/12')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
