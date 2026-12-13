#!/usr/bin/env python3
"""Derive FFN1 input-residual work from the original, SHA-checked host trace.

For every layer, compute a per-column signed mode, breaking ties toward the
smaller value. Clamp the pivot so every input minus pivot still fits int8.
Per-row sparsity and group unions are independent of the execution backend.
The device_macs, cpu_macs and saved_macs columns model enabling this only
at FFN1 ops 256, 298 and 340. Count all K*N bias products, even for zero
coefficients. Hashes cover signed int8 bytes in K or row-major MK order.
"""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from ffn1_audit import EVIDENCE, TRACES, M, N, K, FIRST, PERIOD, LAYERS, tensors

ENABLED = (256, 298, 340)
GROUPS = (8, 16, 32, 64)


def pivot(column):
    hist = Counter(column)
    top = max(hist.values())
    tied = [v for v, count in hist.items() if count == top]
    raw = min(tied)
    chosen = min(min(hist)+128, max(max(hist)-127, raw))
    return chosen, int(len(tied) > 1), int(chosen != raw)


def measure(data, enabled):
    if len(data) != M*K:
        raise ValueError('wrong FFN1 input length')
    a = memoryview(data).cast('b')
    base, ties, clamps = zip(*(pivot(a[h::K]) for h in range(K)))
    base_raw = bytes(v & 255 for v in base)
    # A - pivot is a signed difference. Do not wrap it into int8 before checking.
    residual = [v-b for v, b in zip(a, base*M)]
    lo, hi = min(residual), max(residual)
    if lo < -128 or hi > 127:
        raise ValueError('residual overflow')
    raw = bytes(v & 255 for v in residual)
    nonzeros = len(raw)-raw.count(0)
    dense = M*K*N
    device = nonzeros*N if enabled else dense
    cpu = K*N if enabled else 0
    result = dict(enabled=int(enabled), nonzeros=nonzeros, zeros=M*K-nonzeros,
                  zero_fraction=f'{1-nonzeros/(M*K):.9f}', mode_macs=nonzeros*N,
                  dense_macs=dense, device_macs=device, cpu_macs=cpu,
                  saved_macs=dense-device-cpu, tied_columns=sum(ties),
                  clamped_columns=sum(clamps), min_delta=lo, max_delta=hi,
                  pivot_sha256=hashlib.sha256(base_raw).hexdigest(),
                  residual_sha256=hashlib.sha256(raw).hexdigest())
    # Each byte in this integer is one Boolean; OR across rows keeps any active K.
    flags = raw.translate(bytes([0]+[1]*255))
    masks = [int.from_bytes(flags[h:h+K], 'little') for h in range(0, M*K, K)]
    for m in GROUPS:
        kept = active = 0
        for start in range(0, M, m):
            group = masks[start:start+m]
            union = 0
            for mask in group:
                union |= mask
            live = union.to_bytes(K, 'little').count(1)
            kept += live
            active += live*len(group)
        result[f'm{m}_sum_live_k'] = kept
        result[f'm{m}_macs'] = active*N
    return result


def scan(trace, manifest):
    for sample, op, label, tid, data in tensors(trace, manifest):
        if label == 'ADD':
            fc = op+1
            yield dict(sample=sample, layer=(fc-FIRST)//PERIOD, op=fc,
                       input_tensor=tid, **measure(data, fc in ENABLED),
                       raw_zeros=data.count(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, help='original 25-case outputs.bin')
    parser.add_argument('--manifest', type=Path, default=EVIDENCE/'mock-pc/reference.csv')
    parser.add_argument('--out', type=Path, default=EVIDENCE/'ffn1/mode.csv')
    args = parser.parse_args()
    if not args.trace:
        tag = args.manifest.with_name('trace_id.txt')
        args.trace = TRACES / tag.read_text().strip() / 'outputs.bin'
    rows = list(scan(args.trace, args.manifest))
    if [(r['sample'], r['layer']) for r in rows] != [
            (s, layer) for s in range(25) for layer in range(LAYERS)]:
        raise ValueError('incomplete FFN1 sample/layer coverage')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for n in (5, 25):
        batch = rows[:n*LAYERS]
        print('samples', n, *(f'{k}={sum(r[k] for r in batch)}'
                              for k in ('dense_macs', 'device_macs', 'cpu_macs', 'saved_macs')))
        tail = [r for r in batch if r['enabled']]
        print('enabled layers', *(f'{k}={sum(r[k] for r in tail)}' for k in
              ('nonzeros', 'zeros', 'tied_columns', 'clamped_columns', 'mode_macs')))


if __name__ == '__main__':
    main()
