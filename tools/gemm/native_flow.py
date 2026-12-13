#!/usr/bin/env python3
"""Run the original five-sample runner twice per host process.

    python3 tools/gemm/native_flow.py [--pc PC_DIR] [--out NEW_LOG_DIR] [--jobs 4]

To regenerate a missing reference cache on a fresh checkout:
    python3 tools/gemm/pc_suite.py --baseline-only --cases 25 --out Platform/build/native-pc
    python3 tools/gemm/native_flow.py --pc Platform/build/native-pc

Only generated host startup replaces the menu, model embedding and target
startup. The plain link uses minimal.mk unchanged. The counters and observed
links share exactly the same kernels. Only the latter wraps their registrations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from board_suite import COMMON
from pc_suite import BASE, CACHE, CC, CXX, HERE, ROOT, check_inputs, digest, manifest, official_ok

REFERENCE = HERE / 'evidence/guard/mock-pc'
FLAGS = '-DGEMM_MOCK=1 -DGEMM_LEVEL=2 -DGEMM_TILE=64 -DGEMM_FOLD=1'
GRAPH = 'tensorflow/lite/micro/micro_graph.cc'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def original_trace(build, pc):
    trace_id = (pc/'trace_id.txt').read_text().strip()
    require(re.fullmatch('[0-9a-f]{64}-25', trace_id), 'expected 25-case PC trace ID')
    folder = CACHE/'traces'/trace_id
    raw, log, profile = [folder/f for f in ('outputs.bin', 'reference.log', 'reference-host.csv')]
    require(raw.is_file(), 'missing PC trace cache, see --help to regenerate and select it with --pc')
    require(official_ok(log.read_text(), 25) and official_ok((pc/'reference.log').read_text(), 25),
            'original PC checker or trace coverage failed')
    hashes = [digest(path) for path in (raw, log, profile)]
    require((folder/'digests').read_text() == ''.join(hashes), 'corrupt PC trace cache')
    # Bind all raw tensor payloads to the committed manifest, not just the cache stamp.
    manifest(raw, profile, build/'reference.csv', 25)
    require(digest(build/'reference.csv') == digest(pc/'reference.csv') == digest(REFERENCE/'reference.csv'),
            'PC trace differs from guard reference')
    return raw, hashes[0]


def run(cmd, cwd, log):
    print('$', shlex.join(map(str, cmd)), file=log, flush=True)
    result = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    log.write(result.stdout)
    result.check_returncode()
    return result.stdout


def stage(build, out):
    sw = build/'Platform/sw'
    shutil.copytree(ROOT/'Platform/sw', sw, ignore=shutil.ignore_patterns('project.mk'))
    shutil.copyfile(HERE/'minimal.mk', sw/'project.mk')
    app, obj = sw/'app', build/'Platform/build/sw'
    src, generated = obj/'src', obj/'generated'
    with (out/'prepare.log').open('w') as log:
        run(['make', f'TFLM_SRC_ROOT={ROOT}/tflite-micro', 'config', 'prepare-src'], sw, log)
    for actual, path in [(app/'tflm_runner.cc', 'Platform/sw/app/tflm_runner.cc'),
                         (src/GRAPH, 'tflite-micro/' + GRAPH)]:
        original = subprocess.check_output(['git', 'show', f'{BASE}:{path}'], cwd=ROOT)
        require(actual.read_bytes() == original, f'{path} differs from original')
    generated.mkdir(exist_ok=True)
    (generated/'model_data.h').write_text('extern unsigned char g_model[]; extern int g_model_len;\n')
    shutil.copyfile(HERE/'native_host.cc', generated/'native_host.cc')
    return sw, src, generated


def make_flags(sw, mode, log):
    expected = '' if mode == 'off' else FLAGS
    if mode == 'counters':
        expected += ' -DGEMM_AUTO_TRACE=1'
    overrides = [] if mode == 'plain' else ['GEMM_FLAGS=' + expected]
    dry = run(['make', '-n', *overrides, 'link-binary'], sw, log)
    flags = {}
    for name, group in [('app/tflm_runner.cc', 'app'), ('app/gemm_driver.cc', 'app'),
                        (GRAPH, 'tflm'), ('micro/kernels/fully_connected.cc', 'tflm'),
                        ('micro/kernels/batch_matmul.cc', 'tflm')]:
        line, = [s for s in dry.splitlines() if name + ' -o' in s and ' -c ' in s]
        args = [s for s in shlex.split(line) if s.startswith(('-D', '-I'))]
        require(sorted(s for s in args if s.startswith('-DGEMM_')) == sorted(expected.split()),
                f'{name} did not receive the requested switches')
        require(flags.setdefault(group, args) == args, f'inconsistent {group} flags')
    return flags


def compile_links(sw, src, generated, out, mode, jobs, metadata):
    # As in board_smoke.py, exclude target startup and test-only TFLM units.
    exclude = re.compile(r'_test\.cc$|_benchmark\.cc$|arc_mli|ethosu|/tools/|/examples/|'
                         r'/fft2d/|/testdata/|_test_common\.cc$|/test_helper|'
                         r'mock_micro_graph\.cc$|kernel_runner\.cc$|all_ops_resolver\.cc$')
    files = [p for p in sorted(src.rglob('*')) if p.suffix in ('.c', '.cc')
             and not exclude.search(str(p.relative_to(src)))]
    files += [src/'third_party/fft2d/fft4g.c', sw/'app/tflm_runner.cc', sw/'app/perf.cc',
              sw/'app/software_cfu.cc', sw/'app/model_io.cc', sw/'models/bert_stream_fe_profile.cc']
    files += sorted((sw/'app').glob('gemm_*.cc'))
    folder = src.parent/mode
    folder.mkdir()
    with gzip.open(out/(mode + '-build.log.gz'), 'wt') as log:
        flags = make_flags(sw, mode, log)
        metadata['flags'][mode] = flags

        def compile_unit(path, obj, extra=()):
            group = 'tflm' if src in path.parents else 'app'
            cmd = CXX + ['-std=c++11', '-fno-rtti', '-fno-exceptions'] + flags[group]
            if path.suffix == '.c':
                cmd = CC + ['-std=c11'] + [s for s in flags[group] if s.startswith('-I')]
            cmd += ['-O3', '-ffp-contract=off', *extra, '-c', path, '-o', obj]
            print('$', shlex.join(map(str, cmd)), file=log)
            return cmd

        def execute(cmd):
            return subprocess.run(cmd, cwd=sw, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True)

        objects = [folder/f'{i}.o' for i in range(len(files))]
        commands = [compile_unit(p, obj) for p, obj in zip(files, objects)]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for result in pool.map(execute, commands):
                log.write(result.stdout)
                result.check_returncode()
        binaries = {}
        for link in (['counters', 'observed'] if mode == 'counters' else [mode]):
            observed = link in ('off', 'observed')
            resolver = folder/(link + '-resolver.o')
            main = folder/(link + '-host.o')
            rename = ['-Dtflm_register_project_ops=native_register_original'] if observed else []
            size = (sw/'models/bert_medium_int8.tflite').stat().st_size
            for cmd in [compile_unit(sw/'project/tflm_ops.cc', resolver, rename),
                        compile_unit(generated/'native_host.cc', main,
                                     [f'-DMODEL_SIZE={size}', f'-DNATIVE_OBSERVE={int(observed)}'])]:
                result = execute(cmd)
                log.write(result.stdout)
                result.check_returncode()
            binary = folder/link
            run(CXX + objects + [resolver, main, '-o', binary], sw, log)
            metadata['binaries'][link] = digest(binary)
            binaries[link] = binary
    return binaries


def dense_counts():
    """Independently enumerate the pinned dense L2 schedule, 64x64 tiles."""
    fc = [(125, 512, 512)] * 4 + [(125, 2048, 512), (125, 512, 2048)]
    fc = fc * 8 + [(1, 512, 512), (1, 2, 512)]
    heads = [(125, 125, 64), (125, 64, 125)] * (8 * 8)
    counts = dict.fromkeys(COMMON, 0)
    counts.update(fc=len(fc), bmm=16, folded=sum(n for _, n, _ in fc))
    for index, (m, n, k) in enumerate(fc + heads):
        rows, cols = (m + 63) // 64, (n + 63) // 64
        counts['commands'] += rows * cols
        counts['k_chunks'] += rows * cols * ((k + 63) // 64)
        counts['macs'] += m * n * k
        counts['a_bytes'] += m * k * cols
        counts['b_bytes'] += n * k * rows
        counts['read_bytes'] += (m * cols + n * rows) * k
        counts['write_bytes'] += 4 * m * n
        counts['post_bytes'] += 5 * m * n + (4 * n * rows if index < len(fc) else 0)
    return counts


def verify(text, link):
    expected = dense_counts()
    rounds = re.split(r'^NATIVE_ROUND ', text, flags=re.M)
    require(len(rounds) == 3 and not rounds[0], f'{link}: expected two rounds')
    for number, body in enumerate(rounds[1:], 1):
        tag = f'{link} round {number}'
        require(body.startswith(f'{number}\n') and '[FAIL]' not in body and 'ERROR' not in body,
                tag + ' bad round or failure marker')
        statuses = [f'[Status] public_test_{i}: ALL OUTPUTS PASS.' for i in range(5)]
        records = lambda prefix: [line for line in body.splitlines() if line.startswith(prefix)]
        require(records('[Status]') == statuses and
                records(('Total PASS', 'Total FAIL')) == ['Total PASS: 5', 'Total FAIL: 0'],
                tag + ' checker')
        print(tag, 'course checker 5/5', flush=True)
        traced = link in ('off', 'observed')
        require(records('TRACE_OK') == ([f'TRACE_OK sample={s} ops=358' for s in range(5)]
                                        if traced else []), tag + ' byte comparison coverage')
        rows = records('GEMM ')
        require(len(rows) == (5 if link in ('counters', 'observed') else 0), tag + ' summaries')
        for sample, row in enumerate(rows):
            fields = row.split()[1:]
            actual = dict(field.split('=') for field in fields)
            require(len(actual) == len(fields) and actual.keys() == expected.keys(),
                    tag + ' missing, duplicate or unknown counter')
            for key, value in dict(expected, sample=sample).items():
                require(actual[key] == str(value),
                        f'{tag} sample={sample} {key}={actual[key]}, expected {value}')
        commands = expected['commands']
        last = f'NATIVE_LAST_MOCK commands={commands} tile_commands={commands}'
        require(records('NATIVE_LAST_MOCK') == ([] if link == 'off' else [last]),
                tag + ' final sample missing L2 commands')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, help='new directory for evidence')
    parser.add_argument('--pc', type=Path, default=REFERENCE, help='25-case pc_suite.py output directory')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    check_inputs()
    build = Path(tempfile.mkdtemp(prefix='native-', dir=ROOT/'Platform/build'))
    out = args.out.resolve() if args.out else build/'evidence'
    out.mkdir(parents=True)
    print('Build', build, 'evidence', out, flush=True)
    raw, raw_sha = original_trace(build, args.pc)
    sw, src, generated = stage(build, out)
    sources = [sw/'project.mk', sw/'Makefile', sw/'app/tflm_runner.cc', sw/'project/tflm_ops.cc',
               sw/'app/software_cfu.cc', src/GRAPH, generated/'native_host.cc']
    sources += sorted((sw/'app').glob('gemm_*')) + sorted(p for p in (sw/'tflm_patches').rglob('*')
                                                           if p.is_file())
    metadata = dict(base=BASE, head=subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        compiler=subprocess.check_output(CXX + ['--version'], text=True),
        native_flow_sha256=digest(Path(__file__)), trace_id=raw.parent.name, trace_sha256=raw_sha,
        pc_dir=str(args.pc.resolve()), reference_csv_sha256=digest(build/'reference.csv'),
        source_sha256={str(p.relative_to(build)): digest(p) for p in sources},
        binaries={}, flags={}, results={})
    for mode in ('plain', 'counters', 'off'):
        print('Building', mode, flush=True)
        binaries = compile_links(sw, src, generated, out, mode, args.jobs, metadata)
        for link, exe in binaries.items():
            cmd = [exe, sw/'models/bert_medium_int8.tflite']
            if link in ('off', 'observed'):
                cmd.append(raw)
            path = out/(link + '.log')
            with path.open('w') as log:
                result = subprocess.run(cmd, cwd=sw, stdout=log, stderr=subprocess.STDOUT)
            record = dict(exit=result.returncode, command=shlex.join(map(str, cmd)),
                          log_sha256=digest(path), passed=False)
            metadata['results'][link] = record
            try:
                result.check_returncode()
                verify(path.read_text(), link)
                record['passed'] = True
            finally:
                (out/'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('PASS two rounds each, native L2 dispatch and observed/off 3580 outputs each')


if __name__ == '__main__':
    main()
