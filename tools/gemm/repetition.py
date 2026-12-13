#!/usr/bin/env python3
"""Measure exact input-row reuse in original TFLM outputs, independently of GEMM.

Each row represents one sample and one layer. BMM2 counts sum eight separate
heads. With one unique FC input, process a single dense row. Otherwise fold
constant K columns. cpu_macs charges one product per removed K and
output channel for the dynamic bias. No timing or memory charges are inferred.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
TRACES = HERE.parents[1] / 'Platform/build/gemm-suite/traces'
M, HEADS, WIDTH = 125, 8, 64
N = HEADS * WIDTH
BMM_DENSE = HEADS * M * M * WIDTH
FC_DENSE = M * N * N


def check_graph():
    """Check the producer/consumer tensor IDs and matrix dimensions."""
    ops = {int(line.split()[0]): line for line in (EVIDENCE / 'workload.txt').read_text().splitlines()
           if line and line.split()[0].isdigit()}
    for layer in range(8):
        for src, dst, name, shape, size in [
                (27, 31, 'BATCH_MATMUL', '1x8x125x125', 'M=125 N=64 K=125'),
                (33, 34, 'FULLY_CONNECTED', '125x512', 'M=125 N=512 K=512')]:
            src += layer*42
            dst += layer*42
            tid = 150 + src
            if (f' -> {tid}=INT8x{shape}' not in ops[src] or
                    not ops[dst].startswith(f'{dst} {name} in {tid} ') or
                    f' A=INT8x{shape} ' not in ops[dst] or size not in ops[dst]):
                raise ValueError(f'wrong producer or GEMM geometry at op {dst}')


def measure(a, y, k, n):
    """Compare complete byte rows. Verify duplicate rows have the same output."""
    if len(a) != M*k or len(y) != M*n:
        raise ValueError('unexpected matrix shape')
    mapping = {}
    for i in range(M):
        x = a[i*k:(i+1)*k]
        v = y[i*n:(i+1)*n]
        if mapping.setdefault(x, v) != v:
            raise ValueError('identical inputs produced different output rows')
    constant = sum(a[j::k] == a[j:j+1]*M for j in range(k))
    return len(mapping), constant


def layer_stats(sample, layer, inputs, bmm, hidden, output):
    counts = [measure(inputs[h*M*M:(h+1)*M*M], bmm[h*M*WIDTH:(h+1)*M*WIDTH], M, WIDTH)
              for h in range(HEADS)]
    unique, constant = map(sum, zip(*counts))
    fc_rows, fc_const = measure(hidden, output, N, N)
    kept = N if fc_rows == 1 else N-fc_const
    bmm_macs = unique * M * WIDTH
    fc_dedup = fc_rows * N * N
    fc_macs = fc_rows * N * kept
    cpu = (N-kept) * N
    saved = BMM_DENSE + FC_DENSE - bmm_macs - fc_macs
    row = dict(sample=sample, layer=layer, bmm_op=31+42*layer, fc_op=34+42*layer,
               bmm_unique=unique, bmm_constant=constant, fc_unique=fc_rows,
               fc_constant=fc_const, fc_kept=kept, bmm_dense_macs=BMM_DENSE,
               bmm_macs=bmm_macs, fc_dense_macs=FC_DENSE, fc_dedup_macs=fc_dedup,
               fc_macs=fc_macs, cpu_macs=cpu,
               dedup_saved_macs=BMM_DENSE + FC_DENSE - bmm_macs - fc_dedup,
               device_saved_macs=saved, net_saved_macs=saved-cpu)
    for h, (u, c) in enumerate(counts):
        row[f'head{h}_unique'] = u
        row[f'head{h}_constant'] = c
    return row


def scan(trace, manifest):
    check_graph()
    expected = {27: ('SOFTMAX', (1, HEADS, M, M)),
                31: ('BATCH_MATMUL', (1, HEADS, M, WIDTH)),
                33: ('RESHAPE', (M, N)), 34: ('FULLY_CONNECTED', (M, N))}
    with trace.open('rb') as raw, manifest.open() as csvfile:
        records = csv.DictReader(csvfile)

        def payload(sample, op, tid, dtype, size):
            info = next(records, None)
            data = raw.read(size)
            fields = ('sample', 'op', 'tensor', 'type', 'bytes')
            if (not info or len(data) != size or
                    tuple(int(info[f]) for f in fields) != (sample, op, tid, dtype, size)
                    or hashlib.sha256(data).hexdigest() != info['sha256']):
                raise ValueError(f'trace/manifest mismatch at sample {sample} op {op}')
            return info['kind'], data

        for sample in range(25):
            for tid in (0, 1):
                payload(sample, -1, tid, 2, 4*M)
            active = {}
            for op in range(358):
                s, i, tid, dtype, rank, size = struct.unpack('=6i', raw.read(24))
                if (s, i) != (sample, op) or not 0 <= rank <= 8 or not 0 < size < 8000000:
                    raise ValueError(f'invalid trace header at sample {sample} op {op}')
                dims = struct.unpack(f'={rank}i', raw.read(4*rank))
                kind, data = payload(sample, op, tid, dtype, size)
                layer, offset = divmod(op, 42)
                if layer >= 8 or offset not in expected:
                    continue
                if (kind, dims) != expected[offset] or tid != op+150 or dtype != 9:
                    raise ValueError(f'wrong GEMM metadata at op {op}')
                active[offset] = data
                if offset == 34:
                    yield layer_stats(sample, layer, active[27], active[31], active[33], data)
                    active.clear()
        if raw.read(1) or next(records, None):
            raise ValueError('unexpected data after 25 samples')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='original 25-case outputs.bin')
    parser.add_argument('--manifest', type=Path, default=EVIDENCE / 'mock-pc/reference.csv')
    parser.add_argument('--out', type=Path, default=EVIDENCE / 'fast/repetition.csv')
    args = parser.parse_args()
    if not args.trace:
        tag = args.manifest.with_name('trace_id.txt')
        args.trace = TRACES / tag.read_text().strip() / 'outputs.bin'
    rows = list(scan(args.trace, args.manifest))
    if len(rows) != 25*8:
        raise ValueError('incomplete sample/layer coverage')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for n in (5, 25):
        print('samples', n, *(f'{key}={sum(r[key] for r in rows[:n*8])}' for key in
                              ('bmm_unique', 'fc_unique', 'bmm_macs', 'fc_macs', 'cpu_macs',
                               'dedup_saved_macs', 'device_saved_macs', 'net_saved_macs')))


if __name__ == '__main__':
    main()
