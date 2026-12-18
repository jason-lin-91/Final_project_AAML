#!/usr/bin/env python3
"""Recompute coverage, poison policy and paired medians directly from raw logs."""
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.dont_write_bytecode = True
from verify import HERE, ROOT, checker, check, digest

folder = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE/'evidence/v2'
report = json.loads((folder/'summary.json').read_text())
for line in (folder/'sources.sha256').read_text().splitlines():
    sha, name = line.split(maxsplit=1)
    check(digest(ROOT/name) == sha, f'{name}: source changed')
check(len(report['compare']) == 24, 'config count')
for name, row in {**report['compare'], **report['guards']}.items():
    body = (folder/f'{name}.log').read_text()
    checker(body)
    expected = {'poison-33': 51, 'poison-cc': 204, 'san': 51}.get(name, -1)
    check(row['cases'] == (5 if name == 'san' else 25), f'{name}: sample count')
    for i in range(row['cases']):
        line = (f"TRACE_OK sample={i} ops=358 ignored={row['removed']} partial={row['partial']} "
                f"live={row['live']} total=21907421 poison={expected}")
        check(body.splitlines().count(line) == 1, f'{name}: trace or poison mismatch')
        if row['internal']:
            line = f"INTERNAL sample={i} bytes={row['internal']} shared_heads={row['shared'][i]}"
            check(body.splitlines().count(line) == 1, f'{name}: fused output count')
for name in ['runner-v1', 'runner-all']:
    checker((folder/f'{name}.log').read_text(), 2)
print('PASS 24 configurations, 2 x 25 poison samples, 5 sanitizer samples, 25 ISA samples')
for name, rows in report['mac_us'].items():
    setup, invoke, combined = [], [], []
    for i, row in enumerate(rows):
        body = (folder/f'time-{name}-{i}.log').read_text()
        checker(body)
        init, = re.findall(r'^SETUP_US (\d+)$', body, re.M)
        times = [int(t) for t in re.findall(r'^HOST_INVOKE_US \d+ (\d+)$', body, re.M)]
        check(len(times) == 5 and times == row['invoke'] and sum(times) == row['total']
              and int(init) == row['setup'], f'{name}: times')
        setup.append(int(init))
        invoke.append(sum(times))
        combined.append(int(init) + sum(times))
    data = dict(setup=median(setup), invoke=median(invoke), with_setup=median(combined))
    check(data == report['median_us'][name], f'{name}: median')
    print(name, 'five-call medians in us', data)
