#!/usr/bin/env python3
"""Count exact quantized zeros in unmodified TFLM FFN1 results.

A four-output group is row-local and starts on a multiple of four columns.
The two column counts cover rows [0,64) and [64,125) separately. Output zeros
alone do not prove that a MAC or a requantization was actually skipped.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'
TRACES = HERE.parents[1] / 'Platform/build/gemm-suite/traces'
M, N, K = 125, 2048, 512
FIRST, PERIOD, LAYERS = 46, 42, 8


def check_graph():
    """Match each residual ADD -> ReLU expansion -> contraction to the pinned graph."""
    ops = {int(line.split()[0]): line for line in (EVIDENCE / 'workload.txt').read_text().splitlines()
           if line and line.split()[0].isdigit()}
    expected = {}
    for layer in range(LAYERS):
        op = FIRST + layer*PERIOD
        tid = 150+op
        before, fc, after = ops[op-1], ops[op], ops[op+1]
        if (not before.startswith(f'{op-1} ADD in ') or
                not before.endswith(f' -> {tid-1}=INT8x1x{M}x{K}') or
                not fc.startswith(f'{op} FULLY_CONNECTED in {tid-1} ') or
                f' -> {tid}=INT8x1x{M}x{N} weight_zp=0 activation=RELU ' not in fc or
                f' A=INT8x1x{M}x{K} B=INT8x{N}x{K} FC batch=1 M={M} N={N} K={K} ' not in fc or
                fc.split('zero_points(A,B,Y)=')[-1].split(',')[1:] != ['0', '-128'] or
                not after.startswith(f'{op+1} FULLY_CONNECTED in {tid} ') or
                f' -> {tid+1}=INT8x1x{M}x{K} ' not in after or
                f' A=INT8x1x{M}x{N} B=INT8x{K}x{N} FC batch=1 M={M} N={K} K={N} ' not in after or
                ' zero_points(A,B,Y)=-128,0,' not in after):
            raise ValueError(f'wrong FFN graph or quantization at op {op}')
        expected[op-1] = ('ADD', K)
        expected[op] = ('FULLY_CONNECTED', N)
        expected[op+1] = ('FULLY_CONNECTED', K)
    return expected


def measure(data):
    if len(data) != M*N:
        raise ValueError('wrong FFN1 output length')
    # 0x80808080 is independent of endianness. N is divisible by four, so no
    # aligned word can straddle the boundary between two rows.
    groups = sum(x == 0x80808080 for x in memoryview(data).cast('I'))
    first, last = b'\x80'*64, b'\x80'*(M-64)
    return dict(elements=len(data), zero_values=data.count(0x80), groups4=len(data)//4,
                zero_groups4=groups,
                zero_columns64=sum(data[j:64*N:N] == first for j in range(N)),
                zero_columns61=sum(data[64*N+j::N] == last for j in range(N)))


def tensors(trace, manifest):
    expected = check_graph()
    with trace.open('rb') as raw, manifest.open() as stream:
        records = csv.DictReader(stream)

        def payload(sample, op, tid, dtype, size):
            info = next(records, None)
            data = raw.read(size)
            fields = ('sample', 'op', 'tensor', 'type', 'bytes')
            if (not info or len(data) != size or
                    tuple(int(info[f]) for f in fields) != (sample, op, tid, dtype, size) or
                    hashlib.sha256(data).hexdigest() != info['sha256']):
                raise ValueError(f'trace/manifest mismatch at sample {sample} op {op}')
            return info['kind'], data

        for sample in range(25):
            for tid in (0, 1):
                if payload(sample, -1, tid, 2, M*4)[0] != 'INPUT':
                    raise ValueError(f'wrong input at sample {sample} tensor {tid}')
            for op in range(358):
                s, i, tid, dtype, rank, size = struct.unpack('=6i', raw.read(24))
                if (s, i) != (sample, op) or not 0 <= rank <= 8 or not 0 < size < 8000000:
                    raise ValueError(f'invalid trace header at sample {sample} op {op}')
                dims = struct.unpack(f'={rank}i', raw.read(rank*4))
                kind, data = payload(sample, op, tid, dtype, size)
                if op not in expected:
                    continue
                label, cols = expected[op]
                if (tid != op+150 or dtype != 9 or kind != label or
                        dims != (1, M, cols) or size != M*cols):
                    raise ValueError(f'wrong tensor metadata at sample {sample} op {op}')
                yield sample, op, label, tid, data
        if raw.read(1) or next(records, None):
            raise ValueError('unexpected data after 25 samples')


def scan(trace, manifest):
    for sample, op, label, tid, data in tensors(trace, manifest):
        if op in range(FIRST, FIRST+PERIOD*LAYERS, PERIOD):
            yield dict(sample=sample, layer=(op-FIRST)//PERIOD, op=op, tensor=tid,
                       **measure(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='original 25-case outputs.bin')
    parser.add_argument('--manifest', type=Path, default=EVIDENCE / 'mock-pc/reference.csv')
    parser.add_argument('--out', type=Path, default=EVIDENCE / 'ffn1/zeros.csv')
    args = parser.parse_args()
    if not args.trace:
        tag = args.manifest.with_name('trace_id.txt')
        args.trace = TRACES / tag.read_text().strip() / 'outputs.bin'
    rows = list(scan(args.trace, args.manifest))
    if len(rows) != 25*LAYERS:
        raise ValueError('incomplete FFN1 sample/layer coverage')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for n in (5, 25):
        print('samples', n, *(f'{k}={sum(r[k] for r in rows[:n*LAYERS])}'
                              for k in list(rows[0])[4:]))


if __name__ == '__main__':
    main()
