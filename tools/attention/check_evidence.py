#!/usr/bin/env python3
"""Offline verification of experiments.py logs. No builds or trace file required."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys

sys.dont_write_bytecode = True
from verify import HERE, ROOT, SW, checker, check, digest

ARCHIVE = HERE/'evidence/v2'
REV = '54d4695fe79dbc2d9a72e29148e9fa5596f9ebaf'
ALL = 'fixed-lut-tail-layout-norm'
GUARDS = {'poison-33': (25, 51), 'poison-cc': (25, 204), 'san': (5, 51), 'isa': (25, -1)}
TIMED = ('v1', 'fixed-lut-tail', 'fixed-lut-tail-layout', 'fixed-lut-tail-norm', ALL)
BUILD = 'Platform/build/attention'
MODEL = 'Platform/sw/models/bert_medium_int8.tflite'
LUT = [
    'LUT_TEST layer=1 inputs=256 classes=3 histograms=8001 orders=3 bytes=3000375 PASS',
    'LUT_TEST layer=4 inputs=256 classes=2 histograms=126 orders=3 bytes=47250 PASS',
]


def original(name):
    return subprocess.check_output(['git', 'show', f'{REV}:{name}'], cwd=ROOT)


def archived(name):
    return original(f'tools/attention/evidence/v2/{name}').decode()


def check_sources(folder):
    manifest = (folder/'sources.sha256').read_text()
    if folder == ARCHIVE:
        # Only the original location may use the historical source snapshot.
        subprocess.run(['git', '--no-optional-locks', 'diff', '--quiet', REV, '--',
                        'tools/attention/evidence/v2'], cwd=ROOT, check=True)
        check(manifest == archived('sources.sha256'), 'changed v2 manifest')
        for line in manifest.splitlines():
            sha, name = line.split(maxsplit=1)
            check(hashlib.sha256(original(name)).hexdigest() == sha, f'{name}: v2 source')
        return
    # Reconstruct the full experiments.py manifest from this tree. Never read
    # arbitrary paths from a supplied manifest or accept a partial source list.
    sources = [*sorted((SW/'project').glob('attention*')), SW/'project/tflm_ops.cc',
               *sorted(HERE.glob('*.cc')), *sorted(HERE.glob('*.py')), HERE/'inputs.sha256']
    expected = ''.join(f'{digest(p)}  {p.relative_to(ROOT)}\n' for p in sources)
    check(manifest == expected, 'sources.sha256 does not match current experiment sources')


def log(folder, name):
    text = (folder/f'{name}.log').read_text()
    check(text.startswith('$ ') and text.count('\n$ ') == 0, f'{name}: command')
    check(not re.search(r'FIRST_DIFF|ISA_FAULT|runtime error:|Sanitizer|\bERROR\b|\[FAIL\]|error:', text),
          f'{name}: failure diagnostic')
    return text


def binary(mode, cfg):
    return f'{BUILD}/{mode}-' + (cfg if cfg == 'v1' else cfg.upper())


def course(body, name):
    checker(body)
    lines = body.splitlines()
    check([s for s in lines if s.startswith('Total ')] == [
        'Total PASS: 5', 'Total FAIL: 0', *(['Total for 5 samples:'] if name.startswith('runner-') else [])
    ], f'{name}: checker summary')
    outputs = [s for s in lines if s.startswith('Output[')]
    check(len(outputs) == 10 and all(s.startswith(f'Output[{i%2}]: ') and s.endswith(' [PASS]')
                                     for i, s in enumerate(outputs)), f'{name}: public outputs')


def audit(folder, name, scope, cfg, mode='compare', cases=25, poison=-1):
    text = log(folder, name)
    course(text, name)
    suffix = {'isa': '-probe', 'san': '-san'}.get(name, '')
    command = f'$ {binary("audit", cfg)}{suffix} {MODEL} {BUILD}/v1.trace {mode} {cases} {poison}'
    check(text.splitlines()[0] == command, f'{name}: audit command')
    # Compare the complete ordered stream, including any duplicate or malformed
    # records. Each probe must precede its own trace and account for 16 commands.
    expected = LUT.copy() if name == 'san' else []
    single = 0
    for i in range(cases):
        if name == 'isa':
            single += scope['shared'][i]
            n = (i+1)*16
            expected.append(f'ISA_PROBE cumulative={n} single={single} dense={n-single}')
        if scope['internal']:
            expected.append(f"INTERNAL sample={i} bytes={scope['internal']} shared_heads={scope['shared'][i]}")
        expected.append(f"TRACE_OK sample={i} ops=358 ignored={scope['removed']} partial={scope['partial']} "
                        f"live={scope['live']} total=21907421 poison={poison}")
    expected.append('ROUNDED_FLOAT_BYTE_MATCH 0/5 (separate diagnostic)')
    markers = ('LUT_TEST', 'ISA_PROBE', 'INTERNAL', 'TRACE_OK', 'ROUNDED_FLOAT_BYTE_MATCH')
    check([s for s in text.splitlines() if s.lstrip().startswith(markers)] == expected,
          f'{name}: missing, extra or inconsistent audit records')


def check_auxiliary(folder):
    for name, cfg in [('runner-v1', 'v1'), ('runner-all', ALL)]:
        parts = re.split(r'^ROUND (.*)$', log(folder, name), flags=re.M)
        check(parts[0] == f'$ {binary("runner", cfg)} {MODEL}\n' and parts[1::2] == ['1', '2'],
              f'{name}: command or rounds')
        for body in parts[2::2]:
            course(body, name)
    # The proof uses deterministic model data. Only the Python path may vary.
    command, body = log(folder, 'proof').split('\n', 1)
    check(shlex.split(command)[2:] == ['-B', 'tools/attention/proof.py']
          and body == archived('proof.log').split('\n', 1)[1], 'graph proof')
    for name in ('layout-unit', 'layout-build', 'no-model'):
        check(log(folder, name) == archived(name+'.log'), f'{name}: command or result')


def check_timing(folder, report):
    runs = report['mac_us']
    check(set(runs) == set(report['median_us']) == set(TIMED), 'timing variants')
    rounds = len(runs['v1'])
    check(rounds >= 3 and (folder != ARCHIVE or rounds == 5)
          and all(len(rows) == rounds for rows in runs.values()), 'timing rounds')
    required = {f'time-{name}-{i}.log' for name in TIMED for i in range(rounds)}
    check(required == {p.name for p in folder.glob('time-*.log')}, 'timing file set')
    for name, rows in runs.items():
        setup, invoke, combined = [], [], []
        for i, row in enumerate(rows):
            label = f'time-{name}-{i}'
            text = log(folder, label)
            course(text, label)
            check(text.splitlines()[0] == f'$ {binary("timing", name)} {MODEL}', f'{label}: command')
            init, = re.findall(r'^SETUP_US (\d+)$', text, re.M)
            times = re.findall(r'^HOST_INVOKE_US (\d+) (\d+)$', text, re.M)
            check([j for j, t in times] == list('01234'), f'{label}: sample indices')
            us = [int(t) for j, t in times]
            check(row == dict(setup=int(init), invoke=us, total=sum(us)), f'{label}: times')
            setup.append(int(init))
            invoke.append(sum(us))
            combined.append(int(init) + sum(us))
        data = dict(setup=median(setup), invoke=median(invoke), with_setup=median(combined))
        check(data == report['median_us'][name], f'{name}: median')


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def verify(folder):
    folder = folder.resolve()
    check_sources(folder)
    report = json.loads((folder/'summary.json').read_text(), object_pairs_hook=unique)
    # Same model, seed, graph and dispatch scopes for v2 and its reruns. Pin
    # their counts independently of the submitted summary, including live bytes
    # and the shared head count for each sample. Timings are run-specific.
    baseline = json.loads(archived('summary.json'))
    for key in ('flags', 'trace_sha256', 'compare'):
        check(report[key] == baseline[key], f'unexpected {key}')
    configs = baseline['compare']
    check(len(configs) == 24 and set(report['guards']) == set(GUARDS), 'required configs or guards')
    for name, scope in configs.items():
        audit(folder, name, scope, name)
    for name, (cases, poison) in GUARDS.items():
        scope = dict(configs[ALL], cases=cases, shared=configs[ALL]['shared'][:cases])
        check(report['guards'][name] == scope, f'{name}: guard summary')
        audit(folder, name, scope, ALL, cases=cases, poison=poison)
    audit(folder, 'reference', configs['v1'], 'v1', 'record')
    audit(folder, 'drift', configs['v1'], ALL, 'drift', cases=5)
    check_auxiliary(folder)
    check_timing(folder, report)
    return report['median_us']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=ARCHIVE)
    args = parser.parse_args()
    try:
        medians = verify(args.folder)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'FAIL {exc}')
    print('PASS 24 configurations, 2 x 25 poison, 5 sanitizer, 25 ISA (400 commands), '
          'reference, drift, proof, layout, no-model, 2 x 5 per runner')
    for name, result in medians.items():
        print(name, 'five-call medians in us', result)
