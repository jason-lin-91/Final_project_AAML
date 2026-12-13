#!/usr/bin/env python3
"""Check FFN1 counters against the original operator bytes and fast64 work."""
from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from account import MACS, load, reports, require, save
from pc_suite import FAULTS
from ffn1_audit import EVIDENCE, M, K, N, LAYERS, FIRST, PERIOD

CONFIGS = 'pure,off,fast64,resident,lanes,wide4,wide,clamp,center,skip,stream,residual,mix,portable,chain'.split(',')
SAN = 'wide,stream,mix,portable,chain'.split(',')
FFN = M*K*N*LAYERS


def main(root):
    pc = root/'mock-pc'
    prev = EVIDENCE/'fast'
    require((pc/'reference.csv').read_bytes() == (prev/'mock-pc/reference.csv').read_bytes(),
            'previous reference differs')
    old = {(r['config'], int(r['sample'])): r for r in load(prev/'by-sample.csv')}
    zeros, mode, bound = [load(root/(f+'.csv')) for f in ('zeros', 'mode', 'bound')]
    for table in [zeros, mode, bound[::2], bound[1::2]]:
        require([(int(r['sample']), int(r['layer']), int(r['op'])) for r in table] ==
                [(s, i, FIRST+PERIOD*i) for s in range(25) for i in range(LAYERS)],
                'incomplete graph coverage')
    for z, m, a, b in zip(zeros, mode, bound[::2], bound[1::2]):
        require(int(m['enabled']) == int(int(m['layer']) >= 5), 'layer selection')
        require((a['mode'], b['mode']) == ('static','min32') and
                z['zero_values'] == a['zeros'] == b['zeros'], 'independent output count')
        for r in [a, b]:
            require(0 <= int(r['group_certified']) <= int(r['certified']) <= int(r['zeros']),
                    'invalid certificate')
    cases = list(reports(pc, 25, CONFIGS+FAULTS.split(',')))
    for row in reports(root/'mock-san', 5, SAN):
        require(row in cases, 'sanitizer counters differ')
    for r in cases:
        name, sample = r['config'], r['sample']
        tag = f'{name} sample {sample}'
        ref = old['fastall' if name == 'chain' else 'fast64', sample]
        scope = slice(sample*LAYERS, (sample+1)*LAYERS)
        chosen = [x for x in mode[scope] if int(x['enabled'])]
        center = name in ('center', 'residual', 'mix', 'portable')
        skip = name in ('skip', 'residual', 'mix', 'portable')
        clamp = name in ('clamp', 'stream', 'mix', 'portable', 'chain')
        resident = {'resident':512, 'stream':512, 'lanes':512, 'wide':896,
                    'wide4':896, 'mix':320, 'portable':320}.get(name, 0)
        lanes = resident if r['panel'] and name in ('lanes','wide') else 0
        clamped = sum(4*int(x['zero_groups4']) if r['panel'] else int(x['zero_values'])
                      for x in zeros[scope]) if clamp else 0
        shifts = len(chosen) if center else 0
        residual = sum(int(x['zeros']) for x in chosen) if center else 0
        skipped = (residual if center else sum(int(x['raw_zeros']) for x in chosen))*N if skip else 0
        extra = shifts*(3*M*K+K*N+8*N)
        expected = dict(resident_jobs=resident, lane_jobs=lanes, clamped=clamped,
                        skipped_macs=skipped, centered=shifts, residual_zeros=residual)
        for k, value in expected.items():
            if name == 'fast64':
                r[k] = 0
            require(r[k] == value, f'{tag} {k} {r[k]} vs {value}')
        # Apart from these explicit differences, all command and payload
        # counters must be identical to the previous verified schedule.
        changes = dict(cpu_macs=shifts*K*N, macs=-skipped, avoided_macs=skipped,
                       pack_bytes=extra, tensor_bytes=extra)
        for k in ref:
            if k not in ('config', 'panel', 'net_macs', 'saved_macs', 'tensor_with_probes'):
                require(r[k] == int(ref[k])+changes.get(k, 0), f'{tag} {k} disagrees')
        r['ffn1_net_macs'] = FFN-skipped+shifts*K*N
        r['net_macs'] = r['macs']+r['cpu_macs']
        r['saved_macs'] = MACS-r['net_macs']
        r['tensor_with_probes'] = r['tensor_bytes']+r['probe_bytes']
    save(root/'by-sample.csv', cases)
    totals = []
    for limit in (5, 25):
        for name in CONFIGS[2:]:
            counts = Counter()
            for row in cases:
                if row['config'] == name and row['sample'] < limit:
                    counts.update({k:v for k,v in row.items() if k not in ('config','sample')})
            totals.append(dict(cases=limit,config=name,**counts))
        part = [r for r in bound if r['mode'] == 'min32' and int(r['sample']) < limit]
        work = sum(int(r[k]) for r in part for k in ('high_macs','low_group_macs','anchor_macs'))
        print(limit, 'samples, min32 work', work, 'vs dense', FFN*limit)
    save(root/'account.csv', totals)
    print('PASS independent counts, bit bounds, prior schedules, sanitizers')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
