#!/usr/bin/env python3
"""Count exact FFN2 zero-column opportunities in pc_suite.py reference traces.

Run after pc_suite.py --cases 25. Sample 0..4 are public, 5..24 synthetic.
Each CSV row describes one sample/layer. For each m consecutive input rows
(including a short final group), omit a K position only if *all* rows have
A == zA there. Keep at least one K position so bias/quantization still run.
This assumes centered arithmetic or a bias re-folded over the retained K.

m*_b_bytes counts int8 payload if each group fetches its packed weight matrix
once. m*_b_reread_bytes is the excess over a single globally compressed pass
(m125), with the same dummy column if needed. dense_b_bytes is an uncompressed
single pass. Packing copies, indices, repeated reads within groups, padding,
cache/bus effects and latency are outside this estimate. These are not cycles.
BMM2 counts (head, K) pairs zero across all 125 query rows, out of 8 * 125.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
TRACES = HERE.parents[1] / 'Platform/build/gemm-suite/traces'
M, N, K, HEADS = 125, 512, 2048, 8
GROUPS = (125, 64, 32, 16, 1)


def graph():
    """Check each consumer's activation tensor, shape and zero point."""
    ops = {int(line.split()[0]): line for line in (EVIDENCE / 'workload.txt').read_text().splitlines()
           if re.match(r'^\d+ ', line)}
    sources = {}
    for layer in range(8):
        for first, delta, producer, consumer, dims in [
                (46, 1, 'FULLY_CONNECTED', 'FULLY_CONNECTED', (1, M, K)),
                (27, 4, 'SOFTMAX', 'BATCH_MATMUL', (1, HEADS, M, M))]:
            op = first + 42 * layer
            src, dst = ops[op], ops[op + delta]
            shape = 'INT8x' + 'x'.join(map(str, dims))
            tensor = int(src.split(' -> ')[1].split('=')[0])
            za = int(dst.split('zero_points(A,B,Y)=')[1].split(',')[0])
            if (not src.startswith(f'{op} {producer} ') or f' -> {tensor}={shape}' not in src
                    or not dst.startswith(f'{op+delta} {consumer} in {tensor} ')
                    or f' A={shape} ' not in dst or za != -128
                    or (first == 46 and ('activation=RELU' not in src
                                        or f'M={M} N={N} K={K} ' not in dst))):
                raise ValueError(f'unexpected workload at op {op}')
            sources[op] = (layer, tensor, dims, za)
    return sources


def row_masks(a, k, za):
    # Each lane holds one byte, 0 for a quantized zero and 1 otherwise.
    table = bytes(int(x != (za & 255)) for x in range(256))
    flags = a.translate(table)
    return [int.from_bytes(flags[i:i+k], 'little') for i in range(0, len(a), k)]


def active(rows, k):
    mask = 0
    for row in rows:
        mask |= row
    return mask.to_bytes(k, 'little').count(1)


def ffn_stats(a, za):
    rows = row_masks(a, K, za)
    zeros = a.count(za & 255)
    out = dict(zero_values=zeros, zero_fraction=f'{zeros / len(a):.9f}',
               zero_columns=K-active(rows, K), dense_macs=M*K*N, dense_b_bytes=K*N)
    for m in GROUPS:
        saved = packed = 0
        for start in range(0, M, m):
            group = rows[start:start+m]
            kept = max(1, active(group, K))
            saved += len(group) * (K-kept) * N
            packed += kept * N
        out[f'm{m}_saved_macs'] = saved
        out[f'm{m}_b_bytes'] = packed
        out[f'm{m}_b_reread_bytes'] = packed - out['m125_b_bytes']
    return out


def scan(raw, manifest):
    sources = graph()
    with raw.open('rb') as data, manifest.open() as stream:
        records = csv.DictReader(stream)

        def payload(sample, op, tensor, dtype, size):
            record = next(records, None)
            buf = data.read(size)
            if (not record or len(buf) != size or
                    tuple(int(record[x]) for x in ('sample', 'op', 'tensor', 'type', 'bytes'))
                    != (sample, op, tensor, dtype, size) or
                    hashlib.sha256(buf).hexdigest() != record['sha256']):
                raise ValueError(f'trace/manifest mismatch at sample {sample}, op {op}')
            return buf

        for sample in range(25):
            mask = struct.unpack('=125i', payload(sample, -1, 0, 2, 500))
            payload(sample, -1, 1, 2, 500)
            bmm = {}
            for op in range(358):
                s, i, tensor, dtype, rank, size = struct.unpack('=6i', data.read(24))
                if (s, i) != (sample, op) or not 0 <= rank <= 8 or not 0 < size < 8000000:
                    raise ValueError(f'bad header at sample {sample}, op {op}')
                shape = struct.unpack(f'={rank}i', data.read(4 * rank))
                buf = payload(sample, op, tensor, dtype, size)
                if op not in sources:
                    continue
                layer, tid, dims, za = sources[op]
                if dtype != 9 or tensor != tid or shape != dims:
                    raise ValueError(f'expected int8 tensor {tid} with shape {dims}')
                if len(dims) == 4:
                    rows = row_masks(buf, M, za)
                    bmm[layer] = sum(M-active(rows[h*M:(h+1)*M], M) for h in range(HEADS))
                else:
                    yield dict(sample=sample, mask_ones=sum(mask), layer=layer, source_op=op,
                               ffn2_op=op+1, za=za, **ffn_stats(buf, za),
                               bmm2_zero_head_columns=bmm[layer])
        if data.read(1) or next(records, None):
            raise ValueError('unexpected data after 25 samples')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='path to reference outputs.bin')
    parser.add_argument('--manifest', type=Path, default=EVIDENCE / 'mock-pc/reference.csv')
    parser.add_argument('--out', type=Path, default=EVIDENCE / 'sparsity.csv')
    args = parser.parse_args()
    if not args.trace:
        matches = sorted(TRACES.glob('*-25/outputs.bin'))
        if len(matches) != 1:
            parser.error(f'expected one 25-case trace, found {len(matches)}. Specify --trace')
        args.trace = matches[0]
    rows = list(scan(args.trace, args.manifest))
    with args.out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{args.trace} -> {args.out} ({len(rows)} sample/layer pairs)')
    for name, group in [('public', rows[:40]), ('all', rows)]:
        print(name, 'BMM2 zero head-columns', sum(r['bmm2_zero_head_columns'] for r in group))
        for m in GROUPS:
            print(name, f'm={m}', 'saved MACs', sum(r[f'm{m}_saved_macs'] for r in group),
                  'packed B bytes', sum(r[f'm{m}_b_bytes'] for r in group))


if __name__ == '__main__':
    main()
