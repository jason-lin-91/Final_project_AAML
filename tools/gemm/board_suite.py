#!/usr/bin/env python3
"""Stage two isolated diagnostic firmware trees or compare their UART logs offline.

    python3 tools/gemm/board_suite.py stage [--config balanced]
    python3 tools/gemm/board_suite.py compare reference.log candidate.log [--config balanced]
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
from account import MACS
import live_table
from manifest_guard import verify as verify_manifest
from pc_suite import BASE, HERE, ROOT, check_inputs, digest

PC = HERE / 'evidence/mock-pc/reference.csv'
PATCH = 'tflm_patches/tensorflow/lite'
OVERLAY = (
    'app/software_cfu.cc', 'app/gemm_driver.cc', 'app/gemm_driver.h',
    'app/gemm_plan.h', 'app/gemm_node.h', 'app/gemm_wire.h', 'app/gemm_switches.h', 'app/gemm_mock.cc', 'app/gemm_mock.h',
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
    'minimal': (2, 64, 1, 0, 0, 0, 0, 0, 0, 0),
    'planned': (2, 64, 1, 0, 0, 0, 0, 1, 0, 1),
    'handoff': (2, 64, 1, 0, 0, 0, 0, 1, 0, 1),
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
    if config == 'planned':
        flags.update(DISCARD=1)
    if config in ('handoff','planned'):
        flags.update(SPARSE_ROWS=64, UNIQUE=1, CONSTANT=1, PANEL=0)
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
    body = replace_once(source, invocation, f"""const uint64_t start = perf_get_mcycle64();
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
    if args.config == 'planned' and op in live_table.plan()[0]:
        raise ValueError('use a full run for byte dumps of masked outputs')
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
                         ('board_suite.py', 'board_trace.cc', 'board_trace.h', 'live_table.py')},
    }
    if args.config == 'planned':
        manifest['plan_sha256'] = live_table.signature()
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


# gemm::end_sample prints optional groups only for the corresponding paths.
COMMON = set("""sample fc bmm qkv_fills qkv_hits ffn_pairs deferred direct plan_calls
                skip partial folded scans removed pack_bytes scratch_read scratch_write
                commands read_bytes write_bytes macs a_bytes b_bytes bias_bytes loads
                k_chunks tap_bytes post_bytes copy_bytes avoided_macs""".split())
REDUCTION = set('attention_rows projection_rows cpu_macs probe_bytes panel'.split())
FFN1 = set('resident_jobs lane_jobs clamped skipped_macs centered residual_zeros'.split())


def check_dispatch(line, config, sample):
    """Validate the pinned public model's dispatch and workload counters."""
    flags = switches(config)
    fields = COMMON.copy()
    if flags.get('UNIQUE'):
        fields.update(REDUCTION)
    if flags.get('FFN1_RESIDENT'):
        fields.update(FFN1)
    counts = {}
    for field in line.split()[1:]:
        key, _, value = field.partition('=')
        if key not in fields or key in counts or not re.fullmatch('[0-9]+', value):
            raise ValueError(f'invalid or duplicate counter {field!r}')
        counts[key] = int(value)
    if fields != counts.keys():
        raise ValueError(f'missing counters {sorted(fields - counts.keys())}')
    if counts.pop('sample') != sample:
        raise ValueError('out-of-order dispatch record')
    if config == 'off':
        if any(counts.values()):
            raise ValueError('nonzero counters with dispatch disabled')
        return

    # No custom planner is installed by board_trace. A chained FFN consumes
    # its second matrix from scratch, bypassing the standalone sparse scans.
    retained, skip, partial, not_written = (live_table.plan() if flags.get('DISCARD')
                                            else ({}, 0, 0, 0))
    pairs = 8 * flags['FFN']
    scans = flags['SPARSE'] * (8 - pairs - int(341 in retained)) * (1 + 124 // flags['SPARSE_ROWS'])
    l2 = flags['LEVEL'] == 2
    # Current firmware queries once per FC/head. Archived presets counted
    # each sparse group separately and did not consult the chained FFN pair.
    plans = {178} if flags['PLAN'] else {0}
    if flags['PLAN'] and config not in ('handoff','planned'):
        plans.add(178 - 2 * pairs + max(0, scans - 8))
    if counts['plan_calls'] not in plans:
        raise ValueError(f"unexpected plan_calls={counts['plan_calls']} for {config}")
    # FC and BMM output elements before restoring repeated rows. The FFN tap
    # accounts separately for outputs written to scratch instead of memory.
    outputs = 8 * 125 * (5 * 512 + 2048) + 512 + 2 + 8 * 8 * 125 * (125 + 64)
    outputs -= not_written
    if flags.get('UNIQUE'):
        # A planned projection has already been accounted for above.
        outputs -= ((8-int(328 in retained))*125 - counts['projection_rows']) * 512
        outputs -= (8 * 8 * 125 - counts['attention_rows']) * 64
    expected = dict(fc=50, bmm=16, qkv_fills=8 * flags['QKV'], qkv_hits=16 * flags['QKV'],
                    ffn_pairs=pairs, deferred=pairs, direct=8 * flags['BMM_DIRECT'],
                    skip=skip, partial=partial, folded=37378 * flags['FOLD'], scans=scans,
                    tap_bytes=pairs * 125 * 2048,
                    read_bytes=counts['a_bytes'] + counts['b_bytes'] + counts['bias_bytes'],
                    write_bytes=(outputs - counts['tap_bytes']) * (4 if l2 else 1),
                    macs=MACS - counts['avoided_macs'])
    if flags.get('UNIQUE'):
        expected.update(panel=flags['PANEL'])
    if flags.get('FFN1_RESIDENT'):
        # Portable FFN1 centers three layers and uses resident tiles on the other five.
        expected.update(resident_jobs=5 * 2 * 32, lane_jobs=0, centered=3,
                        skipped_macs=2048 * counts['residual_zeros'])
    for name, value in expected.items():
        if counts[name] != value:
            raise ValueError(f'{name}={counts[name]}, expected {value}')
    jobs = counts['commands'] - counts['loads']
    # Each job produces at most one tile, over up to 2048/64 K chunks.
    if jobs * flags['TILE']**2 < outputs or not (jobs <= counts['k_chunks'] <= jobs * 32):
        raise ValueError('inconsistent commands, loads or K chunks')
    uses_slots = flags['REUSE'] or flags['QKV'] or flags['WEIGHTS']
    active = dict(a_bytes=True, b_bytes=True, macs=True,
                  loads=uses_slots, scratch_read=uses_slots, scratch_write=uses_slots,
                  post_bytes=l2, bias_bytes=not l2, removed=scans, pack_bytes=scans,
                  avoided_macs=scans, copy_bytes=pairs or flags.get('UNIQUE'))
    if flags.get('UNIQUE'):
        active.update(attention_rows=True, projection_rows=True, cpu_macs=True, probe_bytes=True)
    if flags.get('FFN1_RESIDENT'):
        active.update(clamped=True, residual_zeros=True)
    for name, enabled in active.items():
        if bool(counts[name]) != bool(enabled):
            raise ValueError(f'unexpected {name}={counts[name]} for {config}')


def parse(path, role, target):
    text = path.read_text(errors='replace')
    lines = text.splitlines()

    def records(prefix):
        return [line for line in lines if line.startswith(prefix)]

    header = re.findall(r'^GEMM_BOARD ([0-9a-f]{16}) (\w+) (\w+) (\w+) dump=(-?\d+),(-?\d+)$',
                        text, re.M)
    if len(records('GEMM_BOARD')) != 1 or len(header) != 1 or header[0][1:3] != (role, target):
        raise ValueError(f'{path}: expected one {target} {role} run')
    pair, _, _, config, sample, op = header[0]
    if config not in (('original',) if role == 'reference' else CONFIGS):
        raise ValueError(f'{path}: unknown configuration')
    source = rf'^TRACE_SOURCE base={BASE}'
    if role == 'candidate':
        source += r' overlay_head=[0-9a-f]{40} overlay_dirty=[01]'
    if (len(records('TRACE_SOURCE')) != 1 or not re.search(source + '$', text, re.M) or
            records('TRACE_SWITCHES') != ['TRACE_SWITCHES ' + switch_line(config)]):
        raise ValueError(f'{path}: missing source SHA or incorrect build flags')
    rows, dump = [], bytearray()
    summaries = 0
    for line in lines:
        if line.startswith('GEMM_ERROR'):
            raise ValueError(f'{path}: {line}')
        if line.startswith('GEMM '):
            if role != 'candidate' or summaries >= 5 or len(rows) != summaries * 358:
                raise ValueError(f'{path}: unexpected dispatch record at op row {len(rows)}')
            try:
                check_dispatch(line, config, summaries)
            except ValueError as exc:
                raise ValueError(f'{path}: {config} sample {summaries}: {exc}') from exc
            summaries += 1
        if line.startswith('GEMM_OP '):
            if role == 'candidate' and summaries != len(rows) // 358 + 1:
                raise ValueError(f'{path}: missing dispatch record for sample {len(rows) // 358}')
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
    statuses = [f'[Status] public_test_{i}: ALL OUTPUTS PASS.' for i in range(5)]
    passed = (records('[Status]') == statuses and '[FAIL]' not in text and
              records(('Total PASS', 'Total FAIL')) == ['Total PASS: 5', 'Total FAIL: 0'])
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
    try:
        pair, _, ref, pos, a, ref_ok = parse(args.reference, 'reference', target)
        pair2, config, cand, pos2, b, cand_ok = parse(args.candidate, 'candidate', target)
        if (pair, pos) != (pair2, pos2):
            raise ValueError('mismatched firmware pair or dump location')
        if getattr(args, 'config', None) and config != args.config:
            raise ValueError(f'expected {args.config}, got {config}')
        manifest = getattr(args, 'manifest', None) or args.candidate.parent/'manifest.json'
        verify_manifest(manifest, args.reference, args.candidate, config, pair, pos, target)
        pc = pc_reference(args.pc)
        expected = live_table.expected_hashes(args.pc, pc) if config == 'planned' else pc
    except ValueError as exc:
        print(f'FAIL {exc}')
        return 1
    print(f'{target} {pair} {config} checker reference={ref_ok} candidate={cand_ok}')
    print(f'PC manifest SHA-256 {digest(args.pc)}')
    for name, run, wanted in [('reference', ref, pc), ('candidate', cand, expected)]:
        diffs = [i for i, (x, y) in enumerate(zip(wanted, run)) if x != y]
        print(f'PC vs {name}: {len(diffs)} / {len(pc)} differing hashes or metadata')
        if diffs:
            j = diffs[0]
            sample, op = divmod(j, 358)
            print(f'PC_FIRST_DIFF sample={sample} op={op} pc={wanted[j]} {name}={run[j]}')
    for i, (left, right) in enumerate(zip(expected if config == 'planned' else ref, cand)):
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
    if not (ref_ok and cand_ok and pc == ref and expected == cand):
        return 1
    dispatch = 'disabled' if config == 'off' else '50 FC and 16 BMM per sample'
    scope = 'masked live-prefix' if config == 'planned' else 'output'
    print(f'PASS 1790 {scope} hashes and metadata match PC, 5/5 checks on both runs, '
          f'candidate mock dispatch {dispatch}')
    return 0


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
    verify.add_argument('--config', choices=CONFIGS, help='require this candidate configuration')
    verify.add_argument('--host', action='store_true', help='only accept native host smoke tests')
    verify.add_argument('--manifest', type=Path, help='defaults to manifest.json beside candidate')
    verify.add_argument('--pc', type=Path, default=PC, help='PC reference.csv with five public cases')
    args = parser.parse_args()
    if args.task == 'stage':
        stage(args)
        return 0
    return compare(args)


if __name__ == '__main__':
    raise SystemExit(main())
