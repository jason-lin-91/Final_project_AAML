#!/usr/bin/env python3
"""Stage two isolated diagnostic firmware trees or compare their UART logs offline.

    python3 tools/gemm/board_suite.py stage [--config balanced]
    python3 tools/gemm/board_suite.py compare reference.log candidate.log
    python3 tools/gemm/board_suite.py stage --dump 0 12

No network, hardware commands, or changes to the checkout. Keep the entire
generated directories, including ignored project.mk. Each tree has the original
Platform Makefiles, menu and counters. On-device diagnostic Invoke totals include
hashing. Only GEMM_OP cycle fields bracket individual registration->invoke calls.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from pc_suite import BASE, HERE, ROOT, check_inputs, digest

PC = HERE / 'evidence/mock-pc/reference.csv'
PATCH = 'tflm_patches/tensorflow/lite'
OVERLAY = (
    'app/software_cfu.cc', 'app/gemm_driver.cc', 'app/gemm_driver.h',
    'app/gemm_switches.h', 'app/gemm_mock.cc', 'app/gemm_mock.h',
    f'{PATCH}/micro/kernels/fully_connected.cc',
    f'{PATCH}/micro/kernels/batch_matmul.cc',
    f'{PATCH}/kernels/internal/reference/fully_connected.h',
    f'{PATCH}/kernels/internal/reference/batch_matmul.h',
)
CONFIGS = {
    'all': (3, 32, 1, 1, 1, 1, 1, 1, 1, 1),
    'all8': (3, 8, 1, 1, 1, 1, 1, 1, 1, 1),
    'balanced': (3, 64, 1, 1, 1, 0, 1, 1, 1, 0),
    'sprint': (3, 64, 1, 1, 1, 0, 1, 1, 1, 1),
    'reduce32': (3, 64, 1, 1, 1, 0, 1, 1, 1, 1),
    'reduce64': (3, 64, 1, 1, 1, 0, 1, 1, 1, 1),
    'portable': (3, 64, 1, 1, 1, 0, 1, 1, 1, 1),
    'sparse': (3, 32, 0, 0, 0, 0, 0, 0, 0, 1),
    'off': (0, 32, 0, 0, 0, 0, 0, 0, 0, 0),
}
SWITCHES = 'LEVEL TILE FOLD REUSE QKV FFN BMM_DIRECT PLAN WEIGHTS SPARSE'.split()


def switches(config):
    mock = config != 'original'
    values = CONFIGS[config] if mock else (0,) * len(SWITCHES)
    flags = dict(MOCK=int(mock), **dict(zip(SWITCHES, values)), SPARSE_ROWS=125 if mock else 0)
    if config in ('reduce32', 'reduce64'):
        # These variants explicitly disable the AArch64-only host fast path.
        flags.update(SPARSE_ROWS=int(config[6:]), UNIQUE=1, CONSTANT=1, PANEL=0)
    if config == 'portable':
        flags.update(SPARSE_ROWS=64, UNIQUE=1, CONSTANT=1, PANEL=0,
                     FFN1_RESIDENT=1, FFN1_CLAMP=1, FFN1_CENTER=1, FFN1_SKIP=1)
    return flags


def switch_line(config):
    flags = ' '.join(f'GEMM_{k}={v}' for k, v in switches(config).items())
    return 'USE_SOFTWARE_CFU=1 ' + flags


# APP_CXXFLAGS in the official Makefile captures APP_DEFINES at parse time.
# TFLM compilation uses CXXFLAGS directly, so it also needs a target-specific
# flag. Neither the original Makefile nor the TFLM tree needs modification.
PROJECT = """MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
USE_SOFTWARE_CFU := 1
APP_DEFINES += -include board_options.h
%.o: CXXFLAGS += -include board_options.h
"""


def replace_once(body, needle, replacement):
    if body.count(needle) != 1:
        raise RuntimeError(f'unexpected firmware source near {needle!r}')
    return body.replace(needle, replacement)


def instrument(tree):
    sw = tree / 'Platform/sw'
    runner = sw / 'app/tflm_runner.cc'
    source = '#include "board_trace.h"\n' + runner.read_text()
    for old, code in [
        ('ProjectOpResolver resolver;', 'if (!board_trace::configure()) return;'),
        ('uint64_t start_cycles =', 'board_trace::begin_sample(sample_index);'),
        ('printf("Inference complete.', 'if (!board_trace::end_sample()) return;'),
    ]:
        indent = '  ' if old.startswith('Project') else '    '
        source = replace_once(source, old, code + '\n' + indent + old)
    runner.write_text(source)
    graph = 'tensorflow/lite/micro/micro_graph.cc'
    source = (tree / 'tflite-micro' / graph).read_text()
    invocation = 'TfLiteStatus invoke_status = registration->invoke(context_, node);'
    body = replace_once(source, invocation, f"""board_trace::begin_op(i);
    const uint64_t start = perf_get_mcycle64();
    {invocation}
    const uint64_t cycles = perf_get_mcycle64() - start;
    if (invoke_status == kTfLiteOk && !board_trace::capture(i, node, context_, cycles))
      return kTfLiteError;""")
    (sw / 'tflm_patches' / graph).write_text('#include "board_trace.h"\n#include "perf.h"\n' + body)
    for name in ('board_trace.h', 'board_trace.cc'):
        shutil.copyfile(HERE / name, sw / 'app' / name)
    (sw / 'project.mk').write_text(PROJECT)


def stage(args):
    check_inputs()
    sample, op = args.dump or (-1, -1)
    if args.dump and not (0 <= sample < 5 and 0 <= op < 358):
        raise ValueError('dump requires a public sample 0..4 and operator 0..357')
    if args.out:
        folder = args.out.resolve()
        folder.mkdir(parents=True, exist_ok=False)
    else:
        cache = ROOT / 'Platform/build/gemm-board'
        cache.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix='stage-', dir=cache))
    print(f'Stage {folder}', flush=True)
    ref, cand = folder / 'reference', folder / 'candidate'
    ref.mkdir()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        archive = Path(temp) / 'base.tar'
        subprocess.run(['git', 'archive', '-o', archive, BASE, 'Platform', 'tflite-micro'],
                       cwd=ROOT, check=True)
        subprocess.run(['tar', 'xf', archive, '-C', ref], check=True)
    instrument(ref)
    shutil.copytree(ref, cand)
    sw = cand / 'Platform/sw'
    for name in OVERLAY:
        dest = sw / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / 'Platform/sw' / name, dest)
    flags = switches(args.config)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain', '--'] +
                                     ['Platform/sw/' + p for p in OVERLAY], cwd=ROOT, text=True)
    manifest = {
        'base': BASE, 'config': args.config, 'features': flags, 'dump': [sample, op],
        'overlay_head': head, 'overlay_changes': status.splitlines(),
        'overlay_sha256': {name: digest(sw / name) for name in OVERLAY},
        'tools_sha256': {name: digest(HERE / name) for name in
                         ('board_suite.py', 'board_trace.cc', 'board_trace.h')},
    }
    pair = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    manifest['pair_id'] = pair
    for tree in [ref, cand]:
        config = 'original' if tree == ref else args.config
        source = f'base={BASE}'
        if tree == cand:
            source += f' overlay_head={head} overlay_dirty={int(bool(status))}'
        header = f"""#pragma once
#define TRACE_ID "{pair}"
#define TRACE_ROLE "{tree.name}"
#define TRACE_CONFIG "{config}"
#define TRACE_SOURCE "{source}"
#define TRACE_SWITCHES "{switch_line(config)}"
#define TRACE_SAMPLE {sample}
#define TRACE_OP {op}
"""
        if tree == cand:
            header += ''.join(f'#define GEMM_{name} {v}\n' for name, v in flags.items())
        (tree / 'Platform/sw/app/board_options.h').write_text(header)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'STAGED {pair} {args.config} including project.mk. No firmware build or board run.',
          flush=True)


def parse(path, role, target):
    text = path.read_text(errors='replace')
    header = re.findall(r'^GEMM_BOARD ([0-9a-f]{16}) (\w+) (\w+) (\w+) dump=(-?\d+),(-?\d+)$',
                        text, re.M)
    if len(header) != 1 or header[0][1:3] != (role, target):
        raise ValueError(f'{path}: expected one {target} {role} run')
    pair, _, _, config, sample, op = header[0]
    if config not in (('original',) if role == 'reference' else CONFIGS):
        raise ValueError(f'{path}: unknown configuration')
    source = rf'^TRACE_SOURCE base={BASE}'
    if role == 'candidate':
        source += r' overlay_head=[0-9a-f]{40} overlay_dirty=[01]'
    if (not re.search(source + '$', text, re.M) or
            'TRACE_SWITCHES ' + switch_line(config) not in text.splitlines()):
        raise ValueError(f'{path}: missing source SHA or incorrect build flags')
    rows, dump = [], bytearray()
    for line in text.splitlines():
        if line.startswith('GEMM_OP '):
            s, i, tid, dtype, n, fnv, cycles = line[8:].split(',')
            if ((int(s), int(i)) != divmod(len(rows), 358) or int(n) <= 0 or
                    not re.fullmatch('[0-9a-f]{8}', fnv) or
                    (int(cycles) <= 0 if target == 'riscv' else int(cycles) != 0)):
                raise ValueError(f'{path}: invalid or out-of-order record {line}')
            rows.append((int(tid), int(dtype), int(n), fnv))
        if line.startswith('GEMM_DATA '):
            _, offset, data = line.split()
            if int(offset) != len(dump):
                raise ValueError(f'{path}: invalid byte dump offsets')
            dump += bytes.fromhex(data)
    pos = int(sample), int(op)
    if len(rows) != 5 * 358:
        raise ValueError(f'{path}: expected 1790 rows, got {len(rows)}')
    if pos != (-1, -1):
        if not (0 <= pos[0] < 5 and 0 <= pos[1] < 358):
            raise ValueError(f'{path}: dump out of bounds')
        _, _, n, fnv = rows[pos[0] * 358 + pos[1]]
        check = 2166136261
        for byte in dump:
            check = ((check ^ byte) * 16777619) & 0xffffffff
        if len(dump) != n or check != int(fnv, 16):
            raise ValueError(f'{path}: incomplete or corrupt dump')
    elif dump:
        raise ValueError(f'{path}: unexpected dump')
    statuses = re.findall(r'^\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.$', text, re.M)
    passed = (statuses == list('01234') and 'Total PASS: 5\nTotal FAIL: 0\n' in text)
    return pair, config, rows, pos, dump, passed


def pc_reference(path):
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            s, i = int(r['sample']), int(r['op'])
            if s >= 5 or i == -1:
                continue
            if (s, i) != divmod(len(rows), 358):
                raise ValueError(f'{path}: unexpected sample/op {s}/{i}')
            rows.append((int(r['tensor']), int(r['type']), int(r['bytes']), r['fnv1a32']))
    if len(rows) != 5 * 358:
        raise ValueError(f'{path}: missing PC reference outputs')
    return rows


def compare(args):
    target = 'host' if args.host else 'riscv'
    pair, _, ref, pos, a, ref_ok = parse(args.reference, 'reference', target)
    pair2, config, cand, pos2, b, cand_ok = parse(args.candidate, 'candidate', target)
    if (pair, pos) != (pair2, pos2):
        raise ValueError('mismatched firmware pair or dump location')
    print(f'{target} {pair} {config} checker reference={ref_ok} candidate={cand_ok}')
    pc = pc_reference(args.pc)
    print(f'PC manifest SHA-256 {digest(args.pc)}')
    for name, run in [('reference', ref), ('candidate', cand)]:
        diffs = [i for i, (x, y) in enumerate(zip(pc, run)) if x != y]
        print(f'PC vs {name}: {len(diffs)} / {len(pc)} differing hashes or metadata')
        if diffs:
            j = diffs[0]
            sample, op = divmod(j, 358)
            print(f'PC_FIRST_DIFF sample={sample} op={op} pc={pc[j]} {name}={run[j]}')
    for i, (left, right) in enumerate(zip(ref, cand)):
        sample, op = divmod(i, 358)
        if left != right or (pos == (sample, op) and a != b):
            print(f'FIRST_DIFF sample={sample} op={op} reference={left} candidate={right}')
            if pos == (sample, op):
                for j, (x, y) in enumerate(zip(a, b)):
                    if x != y:
                        print(f'byte={j} reference=0x{x:02x} candidate=0x{y:02x}')
                        break
            else:
                print(f'Restage both images with --config {config} --dump {sample} {op}')
            return 1
    if not (ref_ok and cand_ok):
        return 1
    print('PASS 1790 output FNV-1a32 hashes, tensor metadata and 5/5 course checks on both runs')
    return 0 if pc == ref == cand else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tasks = parser.add_subparsers(dest='task', required=True)
    prepare = tasks.add_parser('stage')
    prepare.add_argument('--out', type=Path, help='new directory (default under Platform/build/gemm-board)')
    prepare.add_argument('--config', choices=CONFIGS, default='all')
    prepare.add_argument('--dump', nargs=2, type=int, metavar=('SAMPLE', 'OP'))
    verify = tasks.add_parser('compare')
    verify.add_argument('reference', type=Path)
    verify.add_argument('candidate', type=Path)
    verify.add_argument('--host', action='store_true', help='only accept native host smoke tests')
    verify.add_argument('--pc', type=Path, default=PC, help='PC reference.csv with five public cases')
    args = parser.parse_args()
    if args.task == 'stage':
        stage(args)
        return 0
    return compare(args)


if __name__ == '__main__':
    raise SystemExit(main())
