#!/usr/bin/env python3
"""Check FFN1 counters against the original operator bytes and fast64 work."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from account import MACS, load, reports, require, save
from pc_suite import FAULTS, CACHE
from ffn1_audit import EVIDENCE, M, K, N, LAYERS, FIRST, PERIOD, tensors

CONFIGS = 'pure,off,fast64,resident,lanes,wide4,wide,clamp,center,skip,stream,residual,mix,portable,chain'.split(',')
SAN = 'wide,stream,mix,portable,chain'.split(',')
FFN = M*K*N*LAYERS


EXTRA = 'handoff handoff_planner wide_planner mix_planner chain_planner'.split()


def check_bound(row, data):
    """Recompute the work from the original A and per-group certificate counts."""
    dynamic = row['mode'] == 'min32'
    width = 32 if dynamic else M
    certificates = [int(v) for v in row['certified_columns_by_group'].split('|')]
    require(len(certificates) == (M+width-1)//width, 'missing certificate group')
    high = low = grouped = planes = upper = 0
    a = memoryview(data).cast('b')
    require(len(a) == M*K, 'expected original FFN1 input')
    for i, count in enumerate(certificates):
        require(0 <= count <= N, 'invalid group count')
        start = i*width
        rows = min(width, M-start)
        grouped += count*rows
        if not dynamic:
            high = M*N*K
            low = (N-count)*M*K
            planes, upper = 8*high, 7*high
            continue
        for h in range(K):
            column = a[start*K+h:(start+rows)*K:K]
            span = max(column)-min(column)
            high += (span >= 2)*rows*N
            # Low bit after subtracting the minimum can be nonzero iff
            # this group contains values of both parities.
            if any((x ^ column[0]) & 1 for x in column):
                low += rows*(N-count)
            planes += rows*N*span.bit_length()
            upper += rows*N*(span >> 1).bit_length()
    dense = M*N*K
    counts = dict(outputs=M*N, group_certified=grouped, dense_macs=dense,
                  high_macs=high, low_group_macs=low,
                  anchor_macs=len(certificates)*K*N if dynamic else 0,
                  base_planes=8*dense, individual_planes=8*dense-int(row['certified'])*K,
                  group_planes=8*dense-grouped*K, packed_group_planes=7*high+low,
                  range_planes=planes, range_split_group_planes=upper+low)
    for key, expected in counts.items():
        require(int(row[key]) == expected,
                f"sample {row['sample']} op {row['op']} {row['mode']} {key} mismatch")


def check_path(row, name, scalar):
    # A scalar-only run must be requested explicitly. Never infer which path
    # was expected from the observed panel bit.
    panel = int(name != 'portable' and not scalar)
    require(row.get('panel') == panel, name+' unexpected SIMD state')
    resident = {'resident':512, 'stream':512, 'lanes':512, 'wide':896,
                'wide4':896, 'mix':320, 'portable':320}.get(name, 0)
    lanes = resident if panel and name in ('lanes','wide') else 0
    for key, expected in (('resident_jobs', resident), ('lane_jobs', lanes)):
        if name == 'fast64':
            row.setdefault(key, 0)
        require(row.get(key) == expected, name+' unexpected '+key)


def check_full_planners(rows):
    by_key = {(r['config'],r['sample']):r for r in rows}
    for r in rows:
        if not r['config'].endswith('_planner'):
            continue
        baseline = r['config'][:-8]
        expected = by_key[baseline,r['sample']]
        require(r == dict(expected, config=r['config']), f"no-op planner changed {baseline}")


def main(root, guard=False, scalar=False):
    if scalar:
        print('Scalar-only correctness check. No SIMD performance claims.')
    configs = CONFIGS + (EXTRA if guard else [])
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
    trace = CACHE/'traces'/(pc/'trace_id.txt').read_text().strip()/'outputs.bin'
    inputs = [data for _, _, label, _, data in tensors(trace, pc/'reference.csv') if label == 'ADD']
    require(len(inputs) == len(mode), 'incomplete FFN1 input trace')
    for z, m, a, b, data in zip(zeros, mode, bound[::2], bound[1::2], inputs):
        require(int(m['enabled']) == int(int(m['layer']) >= 5), 'layer selection')
        require((a['mode'], b['mode']) == ('static','min32') and
                z['zero_values'] == a['zeros'] == b['zeros'], 'independent output count')
        for r in [a, b]:
            check_bound(r, data)
            require(0 <= int(r['group_certified']) <= int(r['certified']) <= int(r['zeros']),
                    'invalid certificate')
    cases = list(reports(pc, 25, configs+FAULTS.split(',')))
    for row in reports(root/'mock-san', 5, SAN + (EXTRA if guard else [])):
        require(row in cases, 'sanitizer counters differ')
    check_full_planners(cases)
    if guard:
        stress = list(reports(root/'stress', 25, [
            'off','fast64','wide','mix','portable','chain','handoff','handoff_planner','wide_planner']))
        check_full_planners(stress)
        for r in stress:
            if r['sample'] < 5:
                require(r in cases, 'stress and public counters differ')
    for r in cases:
        name, sample = r['config'], r['sample']
        tag = f'{name} sample {sample}'
        name = name.split('_')[0]
        require(r['plan_calls'] == 178, tag+' original FC/head decisions')
        if name == 'handoff':
            require(r['panel'] == r['direct'] == r['loads'] == r['bias_bytes'] == 0 and
                    r['post_bytes'] > 0 and r['write_bytes'] > 0, tag+' L2 contract')
            reference = old['fast64', sample]
            for k in ('macs','cpu_macs','avoided_macs','attention_rows','projection_rows',
                      'removed','scans','pack_bytes','copy_bytes','probe_bytes'):
                require(r[k] == int(reference[k]), tag+' '+k)
            for key in ('resident_jobs','lane_jobs','clamped','skipped_macs','centered','residual_zeros'):
                require(r.setdefault(key, 0) == 0, tag+' unexpected '+key)
            r.update(ffn1_net_macs=FFN,
                     net_macs=r['macs']+r['cpu_macs'], saved_macs=MACS-r['macs']-r['cpu_macs'],
                     tensor_with_probes=r['tensor_bytes']+r['probe_bytes'])
            continue
        ref = old['fastall' if name == 'chain' else 'fast64', sample]
        scope = slice(sample*LAYERS, (sample+1)*LAYERS)
        chosen = [x for x in mode[scope] if int(x['enabled'])]
        center = name in ('center', 'residual', 'mix', 'portable')
        skip = name in ('skip', 'residual', 'mix', 'portable')
        clamp = name in ('clamp', 'stream', 'mix', 'portable', 'chain')
        check_path(r, name, scalar)
        clamped = sum(4*int(x['zero_groups4']) if r['panel'] else int(x['zero_values'])
                      for x in zeros[scope]) if clamp else 0
        shifts = len(chosen) if center else 0
        residual = sum(int(x['zeros']) for x in chosen) if center else 0
        skipped = (residual if center else sum(int(x['raw_zeros']) for x in chosen))*N if skip else 0
        extra = shifts*(3*M*K+K*N+8*N)
        expected = dict(clamped=clamped,
                        skipped_macs=skipped, centered=shifts, residual_zeros=residual)
        for k, value in expected.items():
            if name == 'fast64':
                r.setdefault(k, 0)
            require(r[k] == value, f'{tag} {k} {r[k]} vs {value}')
        # Apart from these explicit differences, all command and payload
        # counters must be identical to the previous verified schedule.
        changes = dict(cpu_macs=shifts*K*N, macs=-skipped, avoided_macs=skipped,
                       pack_bytes=extra, tensor_bytes=extra)
        for k in ref:
            if k not in ('config', 'panel', 'plan_calls', 'net_macs', 'saved_macs', 'tensor_with_probes'):
                require(r[k] == int(ref[k])+changes.get(k, 0), f'{tag} {k} disagrees')
        r['ffn1_net_macs'] = FFN-skipped+shifts*K*N
        r['net_macs'] = r['macs']+r['cpu_macs']
        r['saved_macs'] = MACS-r['net_macs']
        r['tensor_with_probes'] = r['tensor_bytes']+r['probe_bytes']
    save(root/'by-sample.csv', cases)
    totals = []
    for limit in (5, 25):
        for name in configs[2:]:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--guard', action='store_true', help='also verify handoff and full planners')
    parser.add_argument('--scalar', action='store_true', help='expect a scalar-only mock backend')
    args = parser.parse_args()
    main(args.folder, args.guard, args.scalar)
