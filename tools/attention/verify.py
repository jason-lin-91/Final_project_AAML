#!/usr/bin/env python3
"""Mac checks on the unmodified TFLM graph. No target toolchain or network."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / 'tflite-micro'
SW = ROOT / 'Platform/sw'
PATCH = SW / 'tflm_patches'
BUILD = ROOT / 'Platform/build/attention'
MODEL = SW / 'models/bert_medium_int8.tflite'
BASE = '4453172a9523486f8947a4e70e9d01ea8afe4dd2'
OPTIONS = ('FIXED', 'LUT', 'TAIL')
INCLUDES = [PATCH, SW/'app', SW/'models', SW/'project', BUILD, T,
            T/'third_party/flatbuffers/include', T/'third_party/gemmlowp', T/'third_party/ruy']
FLAGS = ['-O3', '-ffp-contract=off', '-DUSE_NPU=0', '-DCFU_SOFTWARE_DEFINED',
         '-DTFLM_MODEL_ENABLED=1', '-DTENSOR_ARENA_SIZE=8000000',
         *['-I' + str(p) for p in INCLUDES]]
CXX = ['c++', '-std=c++11', '-fno-rtti', '-fno-exceptions']


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(cmd, log):
    cmd = list(map(str, cmd))
    process = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    body = process.stdout.decode(errors='replace')
    line = '$ ' + shlex.join(cmd).replace(str(ROOT) + '/', '') + '\n' + body
    log.write(line)
    log.flush()
    if process.returncode:
        raise RuntimeError(line[-2600:])
    return body


def check_inputs():
    for row in (HERE/'inputs.sha256').read_text().splitlines():
        expected, name = row.split()
        check(digest(ROOT/name) == expected, 'changed ' + name)
    for name in ('Platform/sw/app/tflm_runner.cc', 'tflite-micro/tensorflow/lite/micro/micro_graph.cc'):
        check(subprocess.check_output(['git', 'show', BASE + ':' + name], cwd=ROOT)
              == (ROOT/name).read_bytes(), 'modified ' + name)


def kernels(jobs):
    """Compile the course v1 tree once. Feature flags are confined to project files."""
    obj = BUILD/'common'
    obj.mkdir(parents=True, exist_ok=True)
    (BUILD/'model_data.h').write_text(
        '#include <stdint.h>\nextern uint8_t g_model[];\nextern int g_model_len;\n')
    skip = re.compile(r'_test\.cc$|_benchmark\.cc$|arc_mli|ethosu|/tools/|/examples/|'
                      r'/fft2d/|/testdata/|_test_common\.cc$|/test_helper|'
                      r'mock_micro_graph\.cc$|kernel_runner\.cc$|all_ops_resolver\.cc$')
    tree = {p.relative_to(T): p for p in T.rglob('*') if p.suffix in ('.c', '.cc')}
    tree.update({p.relative_to(PATCH): p for p in PATCH.rglob('*.cc')})
    sources = [p for rel, p in sorted(tree.items()) if not skip.search(rel.as_posix())]
    sources += [T/'third_party/fft2d/fft4g.c', SW/'app/model_io.cc', SW/'app/software_cfu.cc',
                SW/'models/bert_stream_fe_profile.cc', SW/'app/tflm_runner.cc', SW/'app/perf.cc']
    objects = [obj/f'{i}-{path.stem}.o' for i, path in enumerate(sources)]
    with (BUILD/'compile.log').open('w') as log:
        def unit(args):
            src, out = args
            compiler = CXX if src.suffix == '.cc' else ['cc', '-std=c11']
            run([*compiler, *FLAGS, '-c', src, '-o', out], log)
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(unit, zip(sources, objects)))
    print('Compiled', len(objects), 'v1 kernel/app units.', flush=True)
    return objects


def link(objects, config, mode, log, exhaustive=False, sanitize=False, probe=False):
    flags = [f'-DMODEL_SIZE={MODEL.stat().st_size}']
    flags += [f'-DATTENTION_{name}=1' for name in config]
    flags += [f'-DATTENTION_AUDIT={int(mode == "audit")}']
    if sanitize:
        flags += ['-fsanitize=address,undefined', '-fno-sanitize-recover=all']
    files = [SW/'project/tflm_ops.cc', SW/'project/attention.cc',
             SW/'project/attention_lut.cc', HERE/(mode + '.cc')]
    if 'NORM' in config:
        files.append(SW/'project/attention_norm.cc')
    if probe:
        check('LAYOUT' in config and mode == 'audit', 'probe requires layout audit')
        objects = [p for p in objects if not p.name.endswith('-software_cfu.o')]
        files.append(HERE/'isa_probe.cc')
    elif 'LAYOUT' in config:
        files.append(SW/'project/attention_layout.cc')
    if exhaustive:
        flags += ['-DATTENTION_LUT_TEST=1']
        files += [HERE/'lut_test.cc']
    binary = BUILD/(mode + '-' + ('-'.join(config) or 'v1') + ('-san' if sanitize else ''))
    if probe:
        binary = binary.with_name(binary.name + '-probe')
    run([*CXX, *FLAGS, *flags, *files, *objects, '-o', binary], log)
    return binary


def checker(body, rounds=1):
    lines = [line for line in body.splitlines() if line.startswith('[Status]')]
    check(lines == [f'[Status] public_test_{i}: ALL OUTPUTS PASS.' for i in range(5)] * rounds
          and body.count('Total PASS: 5\nTotal FAIL: 0') == rounds
          and '[FAIL]' not in body and 'ERROR' not in body, 'course checker')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    check_inputs()
    out = (args.out or BUILD/time.strftime('%Y%m%d-%H%M%S')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print('Logs:', out, flush=True)
    objects = kernels(args.jobs)
    if args.build_only:
        return
    summary = {'base': BASE, 'host': subprocess.check_output(['uname', '-sm'], text=True).strip(),
               'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
               'flags': [f for f in FLAGS if not f.startswith('-I')], 'configs': {}}
    trace = BUILD/'v1.trace'
    speed = {}
    with (BUILD/'links.log').open('w') as log:
        def logged(name, cmd):
            with (out/(name + '.log')).open('w') as f:
                return run(cmd, f)
        def audit(name, exe, mode='compare', cases=25, poison=-1):
            body = logged(name, [exe, MODEL, trace, mode, cases, poison])
            checker(body)
            rows = re.findall(r'^TRACE_OK sample=(\d+) ops=358 ignored=(\d+) partial=(\d+) '
                              r'live=(\d+) total=21907421 poison=(-?\d+)$', body, re.M)
            check([int(row[0]) for row in rows] == list(range(cases)), 'missing op comparisons')
            unique = set(row[1:] for row in rows)
            check(len(unique) == 1, 'inconsistent dispatch')
            ignored, partial, live, marker = map(int, unique.pop())
            check(marker == poison and 'ROUNDED_FLOAT_BYTE_MATCH 0/5' in body,
                  'poison marker or independent rounded-float result changed')
            return dict(ignored=ignored, partial=partial, live=live, samples=cases)
        # Even with feature defines, an unset MODEL_FILE must not need TFLM.
        with (out/'model-off.log').open('w') as f:
            run([*CXX, '-fsyntax-only', *[f'-DATTENTION_{n}=1' for n in OPTIONS],
                 SW/'project/attention.cc', SW/'project/attention_lut.cc'], f)
            f.write('PASS no-model translation units\n')
        # The recorded v1 trace must also equal the previously archived original
        # 5ace82f trace, including inputs, shapes, all op bytes and float outputs.
        baseline = link(objects, (), 'runner', log)
        checker(logged('runner-v1', [baseline, MODEL]), 2)
        reference = link(objects, (), 'audit', log)
        audit('reference', reference, 'record')
        summary['trace_sha256'] = digest(trace)
        check(summary['trace_sha256'] ==
              '82d7797ec4a8b870e708a16613cdd0d00d26972ae7a45db8930d221e1591dcc6',
              'reference diverged from original 25-case PC trace')
        print('Reference 5/5, 25 x 358 original payloads and metadata matched.', flush=True)
        with (out/'proof.log').open('w') as f:
            run([sys.executable, '-B', HERE/'proof.py'], f)
        run([*CXX, *FLAGS, '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
             HERE/'tail_test.cc', '-o', BUILD/'tail_test'], log)
        logged('tail-unit', [BUILD/'tail_test'])
        for bits in (0, 7, 1, 2, 4, 3, 5, 6):
            config = tuple(name for i, name in enumerate(OPTIONS) if bits & (1 << i))
            name = '-'.join(config).lower() or 'v1'
            exe = link(objects, config, 'audit', log) if bits else reference
            if bits in (0, 1, 2, 4, 7):
                speed[name] = link(objects, config, 'timing', log)
            result = audit(name, exe)
            summary['configs'][name] = result
            print(name, '25 x 358 PASS', result, flush=True)
            if bits == 7:
                plain = link(objects, config, 'runner', log)
                checker(logged('runner-all', [plain, MODEL]), 2)
                audit('drift', exe, 'drift', 5)
                for poison in [0x33, 0xcc]:
                    audit(f'poison-{poison:02x}', exe, poison=poison)
                # Only project extension / audit translation units instrumented.
                san = link(objects, config, 'audit', log, exhaustive=True, sanitize=True)
                audit('san-lut', san, cases=5, poison=0x33)
                body = (out/'san-lut.log').read_text()
                for expected in ('layer=1 inputs=256 classes=3 histograms=8001 orders=3 bytes=3000375',
                                 'layer=4 inputs=256 classes=2 histograms=126 orders=3 bytes=47250'):
                    check('LUT_TEST ' + expected + ' PASS' in body, 'histogram coverage')
                print('Unobserved 2 x 5, model guard, poison A/B, sanitizers and LUT PASS', flush=True)
        # Five public calls, separate host startup. No observer, dispatch
        # instrumentation, trace or sanitizer. Alternate order.
        timings = {}
        for round_id in range(3):
            names = list(speed)
            if round_id % 2:
                names.reverse()
            for name in names:
                body = logged(f'time-{name}-{round_id}', [speed[name], MODEL])
                checker(body)
                setup = re.findall(r'^SETUP_US (\d+)$', body, re.M)
                times = [int(x) for x in re.findall(r'^HOST_INVOKE_US \d+ (\d+)$', body, re.M)]
                check(len(setup) == 1 and len(times) == 5, 'timing coverage')
                timings.setdefault(name, []).append(dict(setup_us=int(setup[0]),
                                                         invoke_us=times, sum_us=sum(times)))
        summary['mac_only'] = timings
        check(digest(trace) == summary['trace_sha256'], 'reference data changed')
    check_inputs()
    sources = [*sorted((SW/'project').glob('attention*')), SW/'project/tflm_ops.cc',
               *sorted(HERE.glob('*.cc')), *sorted(HERE.glob('*.py')), HERE/'inputs.sha256']
    (out/'sources.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(ROOT)}\n'
                                               for p in sources))
    (out/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('PASS. Mac results only.', timings, flush=True)


if __name__ == '__main__':
    main()
