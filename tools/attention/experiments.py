#!/usr/bin/env python3
"""Mac-only follow-up to a108e49. No changes to course assets or hardware."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import itertools
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import verify as v

ALL = v.OPTIONS + ('LAYOUT', 'NORM')
TRACE = v.BUILD/'v1.trace'
TRACE_HASH = '82d7797ec4a8b870e708a16613cdd0d00d26972ae7a45db8930d221e1591dcc6'


def key(cfg):
    return '-'.join(cfg).lower() or 'v1'


def verify_trace(body, cfg, cases=25):
    v.checker(body)
    rows = re.findall(r'^TRACE_OK sample=(\d+) ops=358 ignored=(\d+) partial=(\d+) '
                      r'live=(\d+) total=21907421 poison=(-?\d+)$', body, re.M)
    v.check([int(r[0]) for r in rows] == list(range(cases)), 'per-op coverage')
    details = re.findall(r'^INTERNAL sample=(\d+) bytes=(\d+) shared_heads=(\d+)$', body, re.M)
    internal = 250000 if 'LAYOUT' in cfg else 0
    if 'NORM' in cfg:
        chains = (14 if 'TAIL' in cfg else 16) + int('EMBED' in cfg)
        internal += chains * (6*64000 + 4*125)
    v.check([int(i) for i, n, h in details] == (list(range(cases)) if internal else []),
            'missing internal observations')
    v.check(all(int(n) == internal and 0 <= int(h) <= 16 for i,n,h in details),
            'unexpected internal byte count')
    # Unobserved tensors are limited to the independently proved dead regions.
    removed = 90*('FIXED' in cfg) + 6*('LUT' in cfg) + 8*('LAYOUT' in cfg)
    partial = 25*('TAIL' in cfg)
    if 'FIXED' in cfg:
        partial += 6
        if 'NORM' in cfg:
            partial += 5 if 'TAIL' in cfg else 6
    v.check(all((int(r[1]), int(r[2])) == (removed, partial) for r in rows),
            'unexpected skip region')
    v.check(len(set(r[3] for r in rows)) == 1, 'changing compare scope')
    return dict(cases=cases, removed=removed, partial=partial, internal=internal,
                live=int(rows[0][3]), shared=[int(h) for i,n,h in details])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=5)
    args = parser.parse_args()
    v.check(args.workers > 0 and args.rounds >= 3, 'positive workers, >=3 rounds')
    v.check_inputs()
    (v.BUILD/'v2').mkdir(parents=True, exist_ok=True)
    out = (args.out or v.BUILD/'v2'/time.strftime('%Y%m%d-%H%M%S')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print('Evidence:', out, flush=True)
    sources = [*sorted((v.SW/'project').glob('attention*')), v.SW/'project/tflm_ops.cc',
               *sorted(v.HERE.glob('*.cc')), *sorted(v.HERE.glob('*.py')), v.HERE/'inputs.sha256']
    def manifest():
        return ''.join(f'{v.digest(p)}  {p.relative_to(v.ROOT)}\n' for p in sources)
    stamp = manifest()
    (out/'sources.sha256').write_text(stamp)
    objects = v.kernels(min(args.workers * 2, 8))

    def logged(name, cmd):
        with (out/(name + '.log')).open('w') as f:
            return v.run(cmd, f)

    def link(cfg, mode, **kw):
        label = mode + '-' + key(cfg) + ('-extra' if kw else '')
        with (v.BUILD/'v2'/('build-' + label + '.log')).open('w') as log:
            return v.link(objects, cfg, mode, log, **kw)

    v.checker(logged('runner-v1', [link((), 'runner'), v.MODEL]), 2)
    ref = link((), 'audit')
    verify_trace(logged('reference', [ref, v.MODEL, TRACE, 'record', 25, -1]), ())
    v.check(v.digest(TRACE) == TRACE_HASH, 'reference differs from pinned original')
    proof = logged('proof', [sys.executable, '-B', v.HERE/'proof.py'])
    v.check('PASS graph + 8x256 score inputs' in proof, 'graph proof')
    print('V1 2x5 and trace hash match. Proved fixed layers and slice.', flush=True)

    extra = ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    no_model = [*(v.SW/'project').glob('attention*.cc')]
    logged('no-model', [*v.CXX, *['-DATTENTION_'+n+'=1' for n in ALL],
                        '-fsyntax-only', *sorted(no_model)])
    test = v.BUILD/'v2/layout_test'
    logged('layout-build', [*v.CXX, *v.FLAGS, *extra, '-DATTENTION_AUDIT=1',
           '-DATTENTION_LUT=1', '-DATTENTION_LAYOUT=1',
           v.SW/'project/attention_layout.cc', v.HERE/'layout_test.cc', '-o', test])
    v.check('PASS' in logged('layout-unit', [test]), 'layout unit')
    summary = dict(host=subprocess.check_output(['uname','-sm'], text=True).strip(),
                   compiler=subprocess.check_output(['c++','--version'], text=True).splitlines()[0],
                   flags=[f for f in v.FLAGS if not f.startswith('-I')], trace_sha256=TRACE_HASH)
    configs = [tuple(n for n, bit in zip(ALL, b) if bit)
               for b in itertools.product((False,True), repeat=len(ALL)) if not b[3] or b[1]]
    v.check(len(configs) == 24, 'expected 24 valid combinations')

    def check_config(cfg):
        binary = link(cfg, 'audit') if cfg else ref
        name = key(cfg)
        metrics = verify_trace(logged(name, [binary, v.MODEL, TRACE, 'compare', 25, -1]), cfg)
        print('PASS', name, '25 x 358', flush=True)
        return name, metrics

    # Parallelism only for correctness. The benchmark below is sequential.
    configs.reverse()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        summary['compare'] = dict(pool.map(check_config, configs))
    all_names = key(ALL)
    summary['guards'] = {}
    full = v.BUILD/('audit-' + '-'.join(ALL))
    v.checker(logged('runner-all', [link(ALL, 'runner'), v.MODEL]), 2)
    verify_trace(logged('drift', [full, v.MODEL, TRACE, 'drift', 5, -1]), (), 5)
    for var, flags, cases, poison in [('poison-33', {}, 25, 51), ('poison-cc', {}, 25, 204),
                                      ('san', dict(sanitize=True, exhaustive=True), 5, 51),
                                      ('isa', dict(probe=True), 25, -1)]:
        exe = link(ALL, 'audit', **flags) if flags else full
        text = logged(var, [exe, v.MODEL, TRACE, 'compare', cases, poison])
        values = verify_trace(text, ALL, cases)
        v.check(values['shared'] == summary['compare'][all_names]['shared'][:cases],
                'inconsistent sharing across tests')
        if var == 'isa':
            counters = re.findall(r'^ISA_PROBE cumulative=(\d+) single=(\d+) dense=(\d+)$', text, re.M)
            v.check(len(counters) == cases, 'incomplete command coverage')
            for i, (n, single, dense) in enumerate(counters, 1):
                v.check(int(n) == i*16 == int(single)+int(dense)
                        and int(single) == sum(values['shared'][:i]), 'command count')
        if var == 'san':
            v.check(text.count('LUT_TEST layer=') == 2 and 'runtime error:' not in text,
                    'LUT / sanitizer')
        summary['guards'][var] = values
        print('PASS', var, flush=True)

    # The 3-feature configuration is the immediate pre-experiment baseline.
    variants = [(), v.OPTIONS, v.OPTIONS+('LAYOUT',), v.OPTIONS+('NORM',), ALL]
    speed = {key(cfg):link(cfg, 'timing') for cfg in variants}
    timings = {name:[] for name in speed}
    names = list(speed)
    for i in range(args.rounds):
        # Rotate the starting point. In five rounds each variant occupies
        # each position exactly once.
        for name in names:
            text = logged(f'time-{name}-{i}', [speed[name], v.MODEL])
            v.checker(text)
            setup = re.findall(r'^SETUP_US (\d+)$', text, re.M)
            times = re.findall(r'^HOST_INVOKE_US (\d+) (\d+)$', text, re.M)
            v.check(len(setup) == 1 and [int(j) for j,t in times] == list(range(5)), 'timing')
            us = [int(t) for j,t in times]
            timings[name].append(dict(setup=int(setup[0]), invoke=us, total=sum(us)))
        names = names[1:] + names[:1]
        print('Timing round', i+1, flush=True)
    summary['mac_us'] = timings
    summary['median_us'] = {}
    for name, runs in timings.items():
        summary['median_us'][name] = {
            'setup': statistics.median(r['setup'] for r in runs),
            'invoke': statistics.median(r['total'] for r in runs),
            'with_setup': statistics.median(r['total'] + r['setup'] for r in runs)}
    v.check_inputs()
    v.check(stamp == manifest() and v.digest(TRACE) == TRACE_HASH, 'changed sources / trace')
    (out/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('PASS. Mac only:', summary['median_us'], flush=True)


if __name__ == '__main__':
    main()
