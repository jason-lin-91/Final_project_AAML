#!/usr/bin/env python3
"""Mac functional checks with stock host kernels and the course model.

From the repository root, run the following once if common objects are missing:
  python3 -B -c 'import sys; sys.path.insert(0, "tools/attention"); from verify import check_inputs,kernels; check_inputs(); kernels(3)'
Then run python3 -B tools/attention/v4/mac_verify.py --out <new evidence directory>.
No board connection or host runtime speed claim.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import experiments as exp
import verify as v

BASE = '3e32491202170a810f4503caf7e7bfd4fbf3a792'
PROJECT = v.SW / 'project'
COMMON = sorted((v.BUILD / 'common').glob('*.o'))
CONTROLS = {'stock': (), 'old': exp.ALL}
VARIANTS = {'table': exp.ALL + ('TABLE',), 'cfu': exp.ALL + ('TABLE', 'CFU')}


def frozen_sources(dst):
    dst.mkdir()
    names = subprocess.check_output(
        ['git', 'ls-tree', '--name-only', BASE + ':Platform/sw/project'],
        cwd=v.ROOT, text=True).splitlines()
    for name in names:
        if name.startswith(('attention', 'tflm_ops.')):
            (dst / name).write_bytes(subprocess.check_output(
                ['git', 'show', BASE + ':Platform/sw/project/' + name], cwd=v.ROOT))


def audit_overlay(dst):
    # Observe only. Do not relax the byte, path or metadata checks in audit.cc.
    orig = (v.HERE / 'audit.cc').read_text()
    anchor = '    require(op == 358, "coverage");'
    v.check(orig.count(anchor) == 1, 'unexpected audit.cc')
    block = r'''    const unsigned tab = attention::norm_path_calls(1);
    const unsigned cfu = attention::norm_path_calls(2);
    const unsigned calls = drift ? 0u : (14u + ATTENTION_EMBED) * (sample + 1);
    std::printf("NORM_PATH sample=%d table=%u cfu=%u\n", sample, tab, cfu);
#if ATTENTION_CFU
    require(tab == 0 && cfu == calls, "missing CFU dispatch");
#else
    require(tab == calls && cfu == 0, "missing table dispatch");
#endif'''
    dst.write_text('namespace attention { unsigned norm_path_calls(int); }\n'
                   + orig.replace(anchor, anchor + '\n' + block))


def build(dst, project, config, audit, log, sanitize=False):
    flags = ['-I' + str(project), *v.FLAGS, f'-DMODEL_SIZE={v.MODEL.stat().st_size}',
             f'-DATTENTION_AUDIT={int(audit)}',
             *['-DATTENTION_' + x + '=1' for x in config]]
    if sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    harness = v.HERE / ('audit.cc' if audit else 'runner.cc')
    if audit and 'TABLE' in config:
        harness = dst.parent / 'audit_v4.cc'
    sources = ['tflm_ops.cc', 'attention.cc', 'attention_lut.cc']
    if config:
        sources += ['attention_layout.cc', 'attention_norm.cc']
    v.run([*v.CXX, *flags, *(project / s for s in sources), harness, *COMMON, '-o', dst], log)


def outputs(body, rounds):
    v.checker(body, rounds)
    values = re.findall(r'^Output\[([01])\]: Actual=(-?\d+\.\d{6}), Golden=(-?\d+\.\d{6}) \[PASS\]$', body, re.M)
    v.check([a for a, _, _ in values] == list('01' * 5 * rounds), 'output count or order')
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--controls-only', action='store_true')
    args = ap.parse_args()
    v.check_inputs()
    v.check(len(COMMON) == 151, 'compile common objects first as in the docstring')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = [v.HERE / name for name in ('verify.py', 'experiments.py', 'audit.cc',
                                        'runner.cc', 'inputs.sha256')]
    files += [Path(__file__).resolve(), v.SW / 'app/cfu.h']
    if not args.controls_only:
        files += sorted(PROJECT.glob('attention*')) + sorted(PROJECT.glob('tflm_ops.*'))

    def fingerprint(paths):
        return ''.join(f'{v.digest(p)}  {p.relative_to(v.ROOT)}\n' for p in paths)

    before, objects = fingerprint(files), fingerprint(COMMON)
    (out / 'sources.sha256').write_text(before)
    (out / 'common.sha256').write_text(objects)

    def run(name, *cmd):
        with (out / (name + '.log')).open('w') as f:
            return v.run(cmd, f)

    summary = dict(project_base=BASE, trace_sha256=exp.TRACE_HASH,
                   host=run('platform', 'uname', '-sm').strip(),
                   compiler=run('compiler', 'c++', '--version').splitlines()[0],
                   flags=[x for x in v.FLAGS if not x.startswith('-I')], results={})
    configs = dict(CONTROLS)
    if not args.controls_only:
        configs.update(VARIANTS)
    with tempfile.TemporaryDirectory(dir=v.BUILD) as temp, (out / 'build.log').open('w') as log:
        tmp = Path(temp)
        old = tmp / 'old'
        frozen_sources(old)
        audit_overlay(tmp / 'audit_v4.cc')
        trace = tmp / 'reference.trace'
        for name, config in configs.items():
            project = old if name in CONTROLS else PROJECT
            runner = tmp / (name + '-runner')
            build(runner, project, config, False, log)
            raw = run(name + '-runner', runner, v.MODEL)
            v.check(re.findall(r'^ROUND (\d+)$', raw, re.M) == ['1', '2'], name + ' runner')
            scores = outputs(raw, 2)
            if name == 'stock':
                stock = scores[:10]
            v.check(scores == stock * 2, name + ' repeated outputs vs stock')
            print(name, '2 x 5 runner PASS', flush=True)

            def audit(label, exe, mode='compare', cases=25, poison=-1):
                body = run(label, exe, v.MODEL, trace, mode, cases, poison)
                cfg = () if mode == 'drift' else config
                data = exp.verify_trace(body, cfg, cases)
                v.check(outputs(body, 1) == stock, label + ' checker outputs')
                v.check(data['live'] == (11086301 if cfg else 21907421), label + ' changed scope')
                v.check(body.count(' poison=' + str(poison) + '\n') == cases, label + ' poison')
                v.check('runtime error:' not in body, label + ' sanitizer')
                if name in VARIANTS:
                    counts = re.findall(r'^NORM_PATH sample=(\d+) table=(\d+) cfu=(\d+)$', body, re.M)
                    expected = [(str(i), str((i+1)*14 if cfg and name == 'table' else 0),
                                 str((i+1)*14 if cfg and name == 'cfu' else 0)) for i in range(cases)]
                    v.check(counts == expected, 'unexpected normalization dispatch')
                return data

            exe = tmp / (name + '-audit')
            build(exe, project, config, True, log)
            data = audit(name, exe, 'record' if name == 'stock' else 'compare')
            if name == 'stock':
                v.check(v.digest(trace) == exp.TRACE_HASH, 'stock differs from original TFLM trace')
            if name in VARIANTS:
                v.check(data == summary['results']['old']['audit'], name + ' scope vs old')
            row = dict(options=config, rounds=2, audit=data)
            print(name, '25 x 358 PASS, live bytes/sample', data['live'], flush=True)
            if name in VARIANTS:
                for poison in (51, 204):
                    v.check(audit(f'{name}-poison-{poison:02x}', exe, poison=poison) == data,
                            name + ' changed dispatch under poison')
                audit(name + '-drift', exe, mode='drift', cases=5)
                sanitized = tmp / (name + '-san')
                build(sanitized, project, config, True, log, sanitize=True)
                audit(name + '-san', sanitized, cases=5, poison=51)
                row.update(poison_25=[51, 204], drift_cases=5, project_asan_ubsan_cases=5)
                print(name, '2 x 25 poisoned, 5 drift + 5 ASan/UBSan PASS', flush=True)
            summary['results'][name] = row
        v.check(v.digest(trace) == exp.TRACE_HASH, 'reference modified')
    v.check_inputs()
    v.check(fingerprint(files) == before and fingerprint(COMMON) == objects, 'source/object drift')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('PASS Mac only', out, flush=True)


if __name__ == '__main__':
    main()
