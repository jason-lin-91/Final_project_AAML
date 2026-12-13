#!/usr/bin/env python3
"""Cross-check workload reduction independently from baseline input bytes."""
from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from account import load, save, reports, require
from pc_suite import FAULTS

CONFIGS = ('pure off group32 group64 unique constant panel rows32 reduce32 packed32 '
           'fast16 fast32 fast64 fast125 fastall').split()
GROUPS = dict(group32=32, group64=64, packed32=32, rows32=32, reduce32=32,
              fast16=16, fast32=32, fast64=64, fast125=125)
SAN = ['constant', 'fast32', 'fast64', 'fastall']


def check(row, ref, sparse):
    name = row['config']
    both = name == 'reduce32' or name.startswith('fast')
    unique = name in ('unique', 'rows32') or both
    constant = name == 'constant' or both
    group = GROUPS.get(name)
    expected = cpu = bmm = fc = 0
    for layer, stats in zip(ref, sparse):
        if group:
            expected += int(stats[f'm{group}_saved_macs'])
        if unique:
            bmm += int(layer['bmm_unique'])
            fc += int(layer['fc_unique'])
            expected += int(layer['dedup_saved_macs'])
        elif constant:
            fc += 125
        if constant:
            # Skipping dedup leaves all 125 rows. If all columns are
            # constant the dense mock requires a dummy final K column.
            kept = int(layer['fc_kept']) if unique else max(1,512-int(layer['fc_constant']))
            products = (512-kept)*512
            expected += products*(int(layer['fc_unique']) if unique else 125)
            cpu += products
    for key in ('cpu_macs','attention_rows','projection_rows','panel','probe_bytes'):
        row.setdefault(key, 0)
    actual = (row['avoided_macs'],row['cpu_macs'],row['attention_rows'],row['projection_rows'])
    require(actual == (expected,cpu,bmm,fc), f"{name} sample {row['sample']} count mismatch "
            f"{actual} vs {(expected,cpu,bmm,fc)}")
    row['net_macs'] = row['macs']+cpu
    row['saved_macs'] = expected-cpu
    row['tensor_with_probes'] = row['tensor_bytes']+row['probe_bytes']
    return row


def main():
    d = Path(sys.argv[1])
    ref, sparse = load(d/'repetition.csv'), load(d/'sparsity.csv')
    for rows in [ref, sparse]:
        require([(int(r['sample']),int(r['layer'])) for r in rows] ==
                [(i,j) for i in range(25) for j in range(8)], 'incomplete independent reference')
    def verify(row):
        start = row['sample']*8
        return check(row, ref[start:start+8], sparse[start:start+8])
    cases = [verify(r) for r in reports(d/'mock-pc',25,CONFIGS+FAULTS.split(','))]
    for r in reports(d/'mock-san',5,SAN):
        require(verify(r) in cases, 'sanitizer counters differ')
    # Changing only the CPU inner loop must preserve every logical command.
    for left,right in [('group32','packed32'),('reduce32','fast32')]:
        def select(name):
            return [{k:v for k,v in row.items() if k not in ('config','panel')}
                    for row in cases if row['config'] == name]
        require(select(left) == select(right), f'panel changed payload {left} {right}')
    save(d/'by-sample.csv', cases)
    totals = []
    for n in [5,25]:
        for name in CONFIGS[2:]:
            total = Counter()
            for row in cases:
                if row['config'] == name and row['sample'] < n:
                    total.update({k:v for k,v in row.items() if k not in ('sample','config')})
            totals.append(dict(cases=n, config=name, **total))
            if n == 5:
                print(name, total['net_macs'], 'MAC including CPU bias,',
                      total['tensor_with_probes'], 'B including probes')
    save(d/'account.csv', totals)
    print('PASS per-sample device and CPU MAC, exact row and column counts, panel and sanitizer parity')


if __name__ == '__main__':
    main()
