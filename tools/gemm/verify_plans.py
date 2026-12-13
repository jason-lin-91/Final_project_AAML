#!/usr/bin/env python3
"""Audit each whole-model decision against the proof, including its copy cost."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from account import MACS, load, reports, require, save
from board_suite import check_dispatch
from live_table import plan, PROOF
from pc_suite import FAULTS, official_ok

BASES = 'handoff fast64 fastall all mix wide'.split()
MODES = 'exact poison dead qk cls'.split()
CONTROL = 'pure off minimal handoff fast64 fastall all mix wide handoff_planner wide_planner chain chain_planner mix_planner'.split()
RUN = CONTROL + [b+'_'+m for b in BASES for m in MODES] + FAULTS.split(',')


def main(root):
    pc = root/'pc'
    require(official_ok((pc/'reference.log').read_text(), 25), 'original checker')
    require((pc/'reference.csv').read_bytes() ==
            (Path(__file__).parent/'evidence/guard/mock-pc/reference.csv').read_bytes(), 'baseline drift')
    records = list(reports(pc, 25, RUN))
    for r in records:
        if r['config'].split('_')[0] in ('all','minimal'):
            r.setdefault('cpu_macs',0)
    by = {(r['config'], r['sample']): r for r in records}
    for name in FAULTS.split(','):
        raw = (pc/(name+'.log')).read_text()
        require('sample=0 op=17' in raw and
                ('missing publish' if name=='fault_sync' else 'field=output') in raw, name)
    for name in ('handoff','mix','chain','wide'):
        for s in range(25):
            require(dict(by[name,s],config=name+'_planner') == by[name+'_planner',s],
                    f'{name}: full planner drift')
    minimal = [s for s in (pc/'minimal.log').read_text().splitlines() if s.startswith('GEMM ')]
    for i, row in enumerate(minimal):
        check_dispatch(row, 'minimal', i)
        require(dict(by['minimal',i],sample=0) == by['minimal',0] and
                by['minimal',i]['commands'] == 1545, 'input-dependent minimal profile')
    live, skip, partial, omitted = plan()
    table = load(PROOF/'mask.csv')
    full = sum(int(r['total_bytes']) for r in table)
    totals = []
    for name in BASES:
        for mode in MODES:
            config = name+'_'+mode
            text = (pc/(config+'.log')).read_text()
            observations = [r for r in text.splitlines() if r.startswith('LIVE ')]
            require(len(observations) == 25, 'missing live counts')
            mask = {op: size for op,size in live.items() if mode != 'exact'
                    and (mode != 'qk' or op < 328) and (mode != 'cls' or op >= 328)}
            ignored = sum(size == 0 for size in mask.values())
            compared = full - sum(int(table[i]['total_bytes'])-v for i,v in mask.items())
            sk, part = (0 if mode == 'cls' else skip), (0 if mode == 'qk' else partial)
            for i,line in enumerate(observations):
                r = by[config,i]
                require(line == f'LIVE sample={i} decisions={sk+part} ignored={ignored} '
                        f'partial={len(mask)-ignored} compared={compared} total={full}', config+' mask')
                require((r['skip'], r['partial'], r['plan_calls']) == (sk,part,178), config+' plan')
                if mode in ('poison','exact'):
                    other = by[name+'_dead',i]
                    require(r['copy_bytes'] == other['copy_bytes']+2*omitted, config+' copy volume')
                    for k in ['macs','cpu_macs','commands','loads','pack_bytes','avoided_macs']:
                        require(r[k] == other[k], config+' work differs at '+k)
                if name == 'handoff' and mode == 'dead':
                    check_dispatch(next(x for x in text.splitlines()
                                        if x.startswith(f'GEMM sample={i} ')), 'planned', i)
            print(f'PASS {config} x25, skip={sk} partial={part} '
                  f'checked={compared}/{full} bytes per sample')
        for variant in [name]+[name+'_'+m for m in MODES]:
            for count in [5,25]:
                subset = [by[variant,i] for i in range(count)]
                aggregate = {k:sum(r[k] for r in subset) for k in
                             ['macs','cpu_macs','copy_bytes','commands','read_bytes','write_bytes']}
                net = aggregate['macs']+aggregate['cpu_macs']
                totals.append(dict(config=variant, cases=count, net_macs=net,
                                   saved_vs_dense=MACS*count-net, **aggregate))
    save(root/'plans.csv', totals)
    print('PASS original checker, controls, 4 negative tests, 30 table variants and copy accounting')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    main(p.parse_args().folder)
