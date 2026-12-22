"""Offline opportunity counts from a pinned, original trace. No inference inputs."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import re
import struct
import sys
import tarfile
import tempfile

PIN = '82d7797ec4a8b870e708a16613cdd0d00d26972ae7a45db8930d221e1591dcc6'
EVIDENCE = Path(__file__).resolve().parents[1] / 'evidence/v5'
CHAINS = [6] + [42*l+k for l in range(7) for k in (35, 48)]
DYNAMIC = (2, 5)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_sample(f, s):
    check(len(f.read(1000)) == 1000, 'inputs')
    data = []
    for op in range(358):
        case, i, tensor, _, rank, n = struct.unpack('<6i', f.read(24))
        check((case, i, tensor) == (s, op, op+150), 'trace order')
        f.read(4*rank)
        data.append(f.read(n))
        check(len(data[-1]) == n, 'tensor length')
    check(data[4] == bytes([127])*125, 'mask outside verified path')
    return data


def coverage(data, masks):
    c = Counter()
    for start in CHAINS:
        mean, inv, gain, offset = [data[start+i] for i in (1, 5, 6, 9)]
        check(len(mean) == len(inv) == 125 and len(gain) == len(offset) == 64000, 'norm')
        by_key = {}
        for r, key in enumerate(zip(mean, inv)):
            span = slice(512*r, 512*(r+1))
            pair = gain[span], offset[span]
            check(by_key.setdefault(key, pair) == pair, 'different pair for same key')
        c.update(norm_rows=125, new_keys=len(by_key), distinct_pairs=len(set(by_key.values())))
    for layer in range(1, 9):
        probs = data[27+42*(layer-1)]
        check(len(probs) == 1000*125, 'softmax')
        fixed = layer not in DYNAMIC
        mask = '0'*1000 if fixed else masks[DYNAMIC.index(layer)]
        for r, bit in enumerate(mask):
            # Unsigned representation of int8 -126, the fixed fill value.
            flat = probs[125*r:125*(r+1)] == bytes([130])*125
            check(bit == '1' or flat, 'incorrect skip')
            c['score_rows'] += 1
            c['flat'] += int(flat)
            c['fixed_skips' if fixed else 'dynamic_skips'] += int(bit == '0')
            c['executed'] += int(bit == '1')
            c['remaining_flat'] += int(bit == '1' and flat)
    return c


def audit(trace, body):
    masks = re.findall(r'^QK_ROWS ([01]{1000})$', body, re.M)
    hits = re.findall(r'^REUSE sample=(\d+) hits=(\d+) aligned=(\d+)$', body, re.M)
    check(len(masks) == 50 and len(hits) == 25, 'expected a 25-case audit log')
    jobs = [int(n) for n in re.findall(r'^GEMM_CMD (\d+) 125 64$', body, re.M)]
    planned = [m[i:i+125].count('1') for m in masks for i in range(0, 1000, 125)]
    check(jobs == [n for n in planned if n], 'score command size or order')
    rows = []
    with trace.open('rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
        check(digest.hexdigest() == PIN, 'wrong trace')
        f.seek(0)
        total = Counter()
        for s in range(25):
            c = coverage(read_sample(f, s), masks[2*s:2*s+2])
            total.update(c)
            check(tuple(map(int, hits[s])) == (s, total['norm_rows']-total['new_keys'],
                                               total['norm_rows']), 'reuse or alignment')
            rows.append(dict(sample=s, **c))
        check(not f.read(1), 'extra samples')
    return rows


def rebuild_trace(tmp):
    # Same unmodified model and 25 cases as check.py. Use existing host objects.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import combined as c
    c.v.check_inputs()
    check(len(c.mac.COMMON) == 151, 'run tools/attention/combined.py first')
    c.check_patches(c.mac.COMMON)
    trace = tmp/'peer.trace'
    with (tmp/'build.log').open('w') as log:
        c.mac.build(tmp/'peer', c.mac.PROJECT, (), True, log)
        raw = c.v.run([tmp/'peer', c.v.MODEL, trace, 'record', 25, -1], log)
        c.exp.verify_trace(raw, ())
    return trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path, nargs='?', help='otherwise rebuild in a temporary directory')
    p.add_argument('--log', type=Path, help='optional fresh both-isa.log')
    p.add_argument('--csv', type=Path)
    args = p.parse_args()
    if args.log:
        body = args.log.read_text()
    else:
        with tarfile.open(EVIDENCE/'checks.tar.gz') as f:
            body = f.extractfile('software/both-isa.log').read().decode()
    with tempfile.TemporaryDirectory() as wd:
        rows = audit(args.trace or rebuild_trace(Path(wd)), body)
    if args.csv:
        with args.csv.open('x', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    for name, group in [('public', rows[:5]), ('generated', rows[5:])]:
        c = Counter()
        for row in group:
            c.update(row)
        del c['sample']
        print(name, dict(c))
        print('Flat rows eliminated %.4f%%, dynamic only %.4f%%' % (
            100*(1-c['remaining_flat']/c['flat']),
            100*c['dynamic_skips']/(c['flat']-c['fixed_skips'])))
        print('Exact coefficient duplicates reused %.4f%%' % (
            100*(c['norm_rows']-c['new_keys'])/(c['norm_rows']-c['distinct_pairs'])))


if __name__ == '__main__':
    main()
