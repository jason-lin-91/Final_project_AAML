#!/usr/bin/env python3
"""Reconcile command counters against the unmodified TFLM output trace."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from pc_suite import DEFAULT, FAULTS, official_ok

MACS = 3273991168
GROUPS = dict(sparse=125, sprint=125, group64=64, group32=32, group16=16)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def reports(root, cases, configs):
    result = load(root/'summary.csv')
    require(len(result) == len(configs)+1 and
            set(r['config'] for r in result) == set(configs) | {'reference'} and
            all(r['result'] == 'PASS' for r in result), 'missing or failed checks')
    for name in configs:
        text = (root/(name+'.log')).read_text()
        if name.startswith('fault_'):
            continue
        require(official_ok(text, cases), name+' public checker or incomplete trace')
        if name == 'pure':
            require('GEMM sample=' not in text, 'pure binary has mock counters')
            continue
        rows = [dict((k, int(v)) for k, v in (field.split('=') for field in line.split()[1:]))
                for line in text.splitlines() if line.startswith('GEMM sample=')]
        require([r['sample'] for r in rows] == list(range(cases)), name+' coverage')
        for r in rows:
            if name == 'off':
                require(not sum(v for k, v in r.items() if k != 'sample'), 'off dispatched')
                continue
            require((r['fc'], r['bmm']) == (50, 16), name+' path count')
            require(r['read_bytes'] == r['a_bytes']+r['b_bytes']+r['bias_bytes'], name+' reads')
            require(r['macs']+r['avoided_macs'] == MACS, name+' total MACs')
            r['device_bytes'] = r['read_bytes']+r['write_bytes']
            # Two passes over each dynamic BMM2 RHS for the stock transpose.
            # Counts are logical tensor payload, excluding cache and control traffic.
            r['transpose_bytes'] = (8-r['direct'])*2*8*125*64
            r['tensor_bytes'] = (r['device_bytes']+r['pack_bytes']+r['post_bytes']+
                                 r['copy_bytes']+r['transpose_bytes']+r['tap_bytes'])
            yield dict(config=name, **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    root = parser.parse_args().folder
    ref = load(root/'sparsity.csv')
    require([(int(r['sample']), int(r['layer'])) for r in ref] ==
            [(s, i) for s in range(25) for i in range(8)], 'incomplete reference sparsity')
    configs = DEFAULT.split(',')
    records = list(reports(root/'mock-pc', 25, configs+FAULTS.split(',')))
    for r in records:
        name, i = r['config'], r['sample']
        group = GROUPS.get(name)
        saved = sum(int(item[f'm{group}_saved_macs']) for item in ref[8*i:8*i+8]) if group else 0
        require(saved == r['avoided_macs'], f'{name} sample {i} MAC mismatch')
    for r in reports(root/'mock-san', 5, ['all', 'sprint', 'group16']):
        require(r in records, 'sanitizer counts differ from release')
    save(root/'by-sample.csv', records)
    totals = []
    for limit in (5, 25):
        for name in configs:
            rows = [r for r in records if r['config'] == name and r['sample'] < limit]
            if not rows:
                continue
            counts = Counter()
            for row in rows:
                counts.update({k: v for k, v in row.items() if k not in ('config', 'sample')})
            totals.append(dict(cases=limit, config=name, **counts))
            if limit == 5:
                print(f"{name:10} {counts['commands']:10} commands {counts['device_bytes']:12} "
                      f"device B {counts['tensor_bytes']:12} tensor B {counts['macs']:12} MAC")
    save(root/'account.csv', totals)
    print('PASS trace, per-case counts, compressed K and sanitizer cross-checks')


if __name__ == '__main__':
    main()
