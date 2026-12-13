#!/usr/bin/env python3
"""Build isolated host reference/candidate binaries and compare every op byte."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_pc import ROOT, HERE, MODEL, check_inputs

BASE = '5ace82fd26a976fe0d868329087c823f4afa19cc'
CACHE = ROOT / 'Platform/build/gemm-suite'
DEFAULT = 'pure,off,dot,tile,fold,int8,reuse,qkv,ffn,bmm,plan,weights,tile16,tile64,sparse,balanced,sprint,group64,group32,group16,all'
FAULTS = 'fault_shift,fault_bias,fault_tail,fault_sync'
CC = shlex.split(os.environ.get('CC', 'cc'))
CXX = shlex.split(os.environ.get('CXX', 'c++'))


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def put(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def reference_tree():
    root = CACHE / BASE
    # Refresh the archived tree on each run. Never overlay candidate files.
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        archive = Path(tmp) / 'base.tar'
        subprocess.run(['git', 'archive', '-o', archive, BASE, 'Platform/sw', 'tflite-micro'],
                       cwd=ROOT, check=True)
        # Extract to an empty directory so stale untracked headers cannot enter the reference.
        tree = Path(tmp) / 'tree'
        tree.mkdir()
        subprocess.run(['tar', 'xf', archive, '-C', tree], check=True)
        if root.exists():
            root.rename(Path(tmp) / 'old')
        tree.rename(root)
    return root


def instrument(src, target):
    body = src.read_text()
    call = 'TfLiteStatus invoke_status = registration->invoke(context_, node);'
    if body.count(call) != 1:
        raise RuntimeError('Unexpected MicroGraph InvokeSubgraph implementation')
    prelude = '''#include "tensorflow/lite/c/common.h"
void suite_before(int);
void suite_after(int, const char*, const TfLiteNode*, TfLiteContext*);
'''
    replacement = '''suite_before(i);
    %s
    if (invoke_status == kTfLiteOk)
      suite_after(i, OpNameFromRegistration(registration), node, context_);''' % call
    put(target, (prelude + body.replace(call, replacement)).encode())


def run_logged(cmd, log):
    log.write('$ ' + shlex.join(map(str, cmd)) + '\n')
    log.flush()
    subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def build(role, args):
    root = reference_tree() if role == 'reference' else ROOT
    folder = CACHE / ('san' if args.sanitize and role != 'reference' else 'release') / role
    folder.mkdir(exist_ok=True, parents=True)
    sw = root / 'Platform/sw'
    tflm = root / 'tflite-micro'
    patch = sw / 'tflm_patches'
    excluded = re.compile(
        r'_test\.cc$|_benchmark\.cc$|arc_mli|ethosu|/tools/|/examples/|'
        r'/fft2d/|/testdata/|_test_common\.cc$|/test_helper|'
        r'mock_micro_graph\.cc$|kernel_runner\.cc$|all_ops_resolver\.cc$'
    )
    tree = {f.relative_to(tflm): f for f in tflm.rglob('*') if f.suffix in ('.c', '.cc')}
    tree.update({f.relative_to(patch): f for f in patch.rglob('*.cc')})
    graph = Path('tensorflow/lite/micro/micro_graph.cc')
    instrument(tree[graph], folder / 'suite_graph.cc')
    tree[graph] = folder / 'suite_graph.cc'
    sources = [src for rel, src in sorted(tree.items()) if not excluded.search(rel.as_posix())]
    sources += [tflm / 'third_party/fft2d/fft4g.c', sw / 'app/model_io.cc',
                sw / 'app/software_cfu.cc', sw / 'models/bert_stream_fe_profile.cc',
                sw / 'project/tflm_ops.cc', HERE / 'suite_main.cc']
    if role != 'reference':
        sources += [sw / 'app/gemm_driver.cc', sw / 'app/gemm_mock.cc']
    includes = [patch, sw / 'app', sw / 'models', sw / 'project', tflm,
                tflm / 'third_party/flatbuffers/include', tflm / 'third_party/gemmlowp',
                tflm / 'third_party/ruy']
    flags = ['-O3', '-ffp-contract=off', '-DCFU_SOFTWARE_DEFINED'] + ['-I' + str(p) for p in includes]
    if role == 'candidate':
        flags += ['-DGEMM_MOCK=1', '-DGEMM_SUITE=1']
    san = []
    if args.sanitize and role != 'reference':
        san = ['-g', '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
               '-fno-omit-frame-pointer']
    flags += san
    objects = [folder / f'{i}.o' for i in range(len(sources))]
    exe = folder / 'suite'
    versions = [subprocess.check_output(tool + ['--version'], text=True) for tool in [CC, CXX]]
    # All header contents and relative paths are included, so adding a patch which
    # shadows a formerly selected header cannot produce a stale cache hit.
    headers = hashlib.sha256()
    for origin in [tflm, sw / 'app', sw / 'models', sw / 'project', patch]:
        for h in sorted(origin.rglob('*')):
            if h.suffix in ('.h', '.hpp', '.inc', '.inl'):
                headers.update(str(h).encode() + b'\0' + h.read_bytes() + b'\0')
    header_id = headers.hexdigest()
    commands = []
    keys = []
    for src, obj in zip(sources, objects):
        tool = CC + ['-std=c11'] if src.suffix == '.c' else CXX + [
            '-std=c++11', '-fno-rtti', '-fno-exceptions']
        cmd = tool + flags + ['-c', str(src), '-o', str(obj)]
        key = hashlib.sha256(json.dumps([versions, cmd, header_id, digest(src)]).encode()).hexdigest()
        keys.append(key)
        commands.append((cmd, obj, key))

    def compile_unit(entry):
        cmd, obj, key = entry
        stamp = obj.with_suffix('.key')
        if obj.exists() and stamp.exists() and stamp.read_text() == key + digest(obj):
            return True, 'cache ' + key + ' ' + shlex.join(cmd) + '\n'
        result = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        if result.returncode == 0:
            stamp.write_text(key + digest(obj))
        return result.returncode == 0, '$ ' + shlex.join(cmd) + '\n' + result.stdout

    print('Build', role, 'in', folder, flush=True)
    with (args.out / (role + '-build.log')).open('w') as log:
        log.write(''.join(versions) + 'headers=' + header_id + '\n')
        failed = False
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for ok, txt in pool.map(compile_unit, commands):
                log.write(txt)
                failed |= not ok
        if failed:
            raise RuntimeError(f'compile failed: {log.name}')
        run_logged(CXX + san + list(map(str, objects)) + ['-o', str(exe)], log)
        key = hashlib.sha256(''.join(keys).encode()).hexdigest()
        # The cache path is reused across builds. Bind this log to the linked binary.
        log.write('binary_sha256=' + digest(exe) + '\n')
        log.write('build_id=' + key + '\n')
    return exe, key


def official_ok(log, count):
    public = min(5, count)
    statuses = re.findall(r'^\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.$', log, re.M)
    return (statuses == [str(i) for i in range(public)] and
            f'Total PASS: {public}\nTotal FAIL: 0\n' in log and
            re.findall(r'^TRACE_OK sample=(\d+) ops=358$', log, re.M) ==
            [str(i) for i in range(count)])


def manifest(raw, profile, target, count):
    # The C++ writer emits two 125-element int32 inputs, then one metadata
    # record, shape, and output payload for each of the 358 operators.
    with raw.open('rb') as data, profile.open() as timings, target.open('w') as out:
        rows = csv.DictReader(timings)
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['sample', 'op', 'kind', 'tensor', 'type', 'bytes', 'fnv1a32', 'sha256'])
        for sample in range(count):
            for tensor in (0, 1):
                buf = data.read(500)
                if len(buf) != 500:
                    raise RuntimeError('missing input')
                writer.writerow([sample, -1, 'INPUT', tensor, 2, 500, '', hashlib.sha256(buf).hexdigest()])
            for op in range(358):
                row = next(rows)
                s, n, tid, dtype, rank, length = struct.unpack('=6i', data.read(24))
                if (s, n, tid, dtype, length) != (sample, op, int(row['tensor']), int(row['type']),
                                                 int(row['bytes'])) or not 0 <= rank <= 8:
                    raise RuntimeError('bad op trace')
                data.read(4 * rank)
                buf = data.read(length)
                if len(buf) != length or int(row['op']) != op or int(row['sample']) != sample:
                    raise RuntimeError('truncated or unsorted op trace')
                writer.writerow([s, n, row['kind'], tid, dtype, length, row['fnv1a32'],
                                 hashlib.sha256(buf).hexdigest()])
        if data.read(1) or next(rows, None):
            raise RuntimeError('unexpected trailing reference data')


def reference(args):
    exe, key = build('reference', args)
    key += f'-{args.cases}'
    folder = CACHE / 'traces' / key
    folder.mkdir(exist_ok=True, parents=True)
    raw = folder / 'outputs.bin'
    log = folder / 'reference.log'
    profile = folder / 'reference-host.csv'
    stamp = folder / 'digests'
    files = [raw, log, profile]
    if not (stamp.exists() and all(p.exists() for p in files) and
            stamp.read_text() == ''.join(map(digest, files))):
        print('Recording 5ace82f reference', args.cases, flush=True)
        with log.open('w') as stream:
            run_logged([exe, MODEL, raw, profile, 'reference', str(args.cases)], stream)
        if not official_ok(log.read_text(), args.cases):
            raise RuntimeError(f'original course checker failed: {log}')
        stamp.write_text(''.join(map(digest, files)))
    for p in [log, profile]:
        (args.out / p.name).write_bytes(p.read_bytes())
    manifest(raw, profile, args.out / 'reference.csv', args.cases)
    (args.out / 'trace_id.txt').write_text(folder.name + '\n')
    print('PASS reference', args.cases * 358, 'op outputs', flush=True)
    return raw


def candidate(exe, raw, config, args):
    log = args.out / (config + '.log')
    profile = args.out / (config + '-host.csv')
    with log.open('w') as out:
        cmd = [str(exe), str(MODEL), str(raw), str(profile), config, str(args.cases)]
        out.write('$ ' + shlex.join(cmd) + '\n')
        out.flush()
        result = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    transcript = log.read_text(errors='replace')
    if config.startswith('fault_'):
        # The command and configuration banner also contain the requested fault.
        expected = ('fault_sync' in transcript.partition('GEMM_ERROR')[2] if config == 'fault_sync'
                    else re.search('FIRST_DIFF sample=0 op=[0-9]+ .* field=output', transcript))
        ok = (result.returncode == (4 if config == 'fault_sync' else 3) and
              bool(expected) and ('op=17 submit missing publish' in transcript
              if config == 'fault_sync' else 'FIRST_DIFF sample=0 op=17 tensor=167' in transcript))
    else:
        ok = result.returncode == 0 and official_ok(transcript, args.cases)
    print('PASS' if ok else 'FAIL', config, 'exit', result.returncode, log, flush=True)
    return config, result.returncode, 'PASS' if ok else 'FAIL'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=CACHE / 'evidence')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--configs', default=DEFAULT,
                        help=f'comma-separated list (default {DEFAULT}). Negative tests: {FAULTS}')
    parser.add_argument('--jobs', type=int, default=min(os.cpu_count() or 1, 6))
    parser.add_argument('--parallel', type=int, default=1)
    parser.add_argument('--cases', type=int, default=25)
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    configs = [] if args.baseline_only else args.configs.split(',')
    if (not 1 <= args.cases <= 25 or min(args.jobs, args.parallel) <= 0 or
            len(set(configs)) != len(configs) or
            any(not re.fullmatch('[a-z][a-z0-9_]*', c) or c == 'reference' for c in configs)):
        parser.error('invalid number of cases/jobs or list of config names')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    check_inputs()
    raw = reference(args)
    binaries = {}
    for role in sorted({'pure' if c == 'pure' else 'candidate' for c in configs}):
        binaries[role] = build(role, args)[0]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        rows = list(pool.map(lambda c: candidate(
            binaries['pure' if c == 'pure' else 'candidate'], raw, c, args), configs))
    with (args.out / 'summary.csv').open('w') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow(['config', 'exit', 'result'])
        out.writerow(['reference', 0, 'PASS'])
        out.writerows(rows)
    return 0 if all(row[-1] == 'PASS' for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
