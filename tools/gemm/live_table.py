"""Cross-check the pinned software plan against the independent Prepare proof."""
from functools import lru_cache
from pathlib import Path
import csv
import hashlib
import re

HERE = Path(__file__).resolve().parent
PROOF = HERE / 'evidence/integration/proof'
HEADER = HERE.parents[1] / 'Platform/sw/app/gemm_plan.h'


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def signature():
    h = hashlib.sha256()
    for path in [HEADER, PROOF/'lut.csv', PROOF/'mask.csv', PROOF/'prefix.csv']:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


@lru_cache(maxsize=1)
def plan():
    table = read(PROOF/'lut.csv')
    if [int(r['bmm_int8']) for r in table] != list(range(-128, 128))*8:
        raise ValueError('incomplete proof')
    mul = []
    for layer in range(8):
        op = 24 + 42*layer
        group = table[256*layer:256*(layer+1)]
        if any(int(r['mul']) != op for r in group):
            raise ValueError('wrong LUT layer')
        if len(set(r['mul_int8'] for r in group)) == 1:
            mul.append(op)
    declared = re.search(r'kConstantMul\[\] = \{([\d, ]+)\}', HEADER.read_text())
    if not declared or mul != [int(s) for s in declared[1].split(',')]:
        raise ValueError('C++ plan disagrees with exhaustive MUL proof')
    mask = read(PROOF/'mask.csv')
    if [int(r['op']) for r in mask] != list(range(358)):
        raise ValueError('invalid mask coverage')
    retained = {}
    skip = partial = removed = 0
    for op, row in enumerate(mask):
        full, keep = int(row['total_bytes']), int(row['compare_prefix_bytes'])
        ignored = any(i-7 <= op < i for i in mul)
        expected = 0 if ignored else full//125 if 328 <= op <= 352 else full
        if keep != expected or (0 < keep < full and keep*125 != full):
            raise ValueError(f'invalid mask at {op}')
        if keep == full:
            continue
        retained[op] = keep
        if row['kind'] in ('FULLY_CONNECTED','BATCH_MATMUL'):
            heads = 8 if row['kind'] == 'BATCH_MATMUL' else 1
            skip += heads if keep == 0 else 0
            partial += heads if keep else 0
            removed += full - keep
    return retained, skip, partial, removed


def expected_hashes(pc_path, pc):
    retained, _, _, _ = plan()
    known = {(int(r['sample']),int(r['op'])):r for r in read(pc_path) if int(r['sample']) < 5}
    rows = read(PROOF/'prefix.csv')
    if [(int(r['sample']),int(r['op'])) for r in rows] != [
            (s, op) for s in range(5) for op in retained]:
        raise ValueError('invalid mask reference coverage')
    result = list(pc)
    for row in rows:
        s, op = int(row['sample']), int(row['op'])
        index = s*358+op
        if known[s,op]['sha256'] != row['sha256'] or int(row['bytes']) != retained[op]:
            raise ValueError(f'wrong reference bytes at {s}/{op}')
        result[index] = (*pc[index][:3], row['fnv1a32'])
    return result
