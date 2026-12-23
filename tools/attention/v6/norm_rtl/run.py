"""Replay row-stat commands through the NPU top. Optional extra driver trace."""
import argparse
from pathlib import Path
import random
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HW = HERE.parents[3] / 'Platform/hw/srcs'


def word(values):
    return int.from_bytes(bytes(x & 255 for x in values), 'little')


def fractional(x, y):
    # Independently implement the two roundings with a nonzero output offset.
    product = (63*x - 37 + 42*y + 68) * 0x6cf91c77
    nudged = product + (2**30 if product >= 0 else 1 - 2**30)
    high = (abs(nudged) >> 31) * (-1 if nudged < 0 else 1)
    scaled = ((abs(high) + 16) >> 5) * (-1 if high < 0 else 1)
    return max(-128, min(127, scaled - 23))


def test_vectors():
    rng = random.Random(61823)
    def values(n):
        return [rng.randrange(-128, 128) for _ in range(n)]

    def load(slot, table):
        yield 5, slot, 0, 0
        for i in range(0, 256, 8):
            yield 6, word(table[i:i+4]), word(table[i+4:i+8]), 0

    yield 0, 0, 0, 0x4e340001
    yield 4, 0, 0, 0x53513601
    yield 15, 0, 0, 0xffffffff
    # A and B are signed identity contributions. Use 1/2 * (2*x) to
    # implement exact saturating add before accumulation and table lookup.
    yield 1, 0, 0x40000000, 0
    yield 2, 1, 0, 0
    for x in range(-128, 128):
        yield 3, x, x, 0

    tables = [[-128]*256, [127]*256, list(range(-128, 128))]
    tables.extend(values(256) for _ in range(13))
    for slot, table in enumerate(tables):
        yield from load(slot, table)

    rows = [([-128]*512, [0]*512), ([127]*512, [0]*512),
            (list(range(-128, 128))*2, [0]*512),
            ([127]+[0]*510+[-128], [0]*512)]
    rows.extend((values(512), values(512)) for _ in range(6))
    for n, (a, b) in enumerate(rows):
        if n == 4:
            yield 1, 0, 0x6cf91c77, 0
            yield 2, word([-5, -23, 0, 0]), 0, 0
            for x in range(-128, 128):
                yield 3, 63*x - 37, 42*x + 68, 0
        q = [max(-128, min(127, x+y)) if n < 4 else fractional(x, y)
             for x, y in zip(a, b)]
        yield 7, 0, 0, 0
        yield 13, 0, 0, 0
        for i in range(0, 512, 4):
            if i == 128:
                # Legacy op 8 must neither save a byte nor change the row sum.
                yield 8, word(a[i:i+4]), word(b[i:i+4]), word(q[i:i+4])
                yield 13, 0, 0, sum(q[:i])
            yield 12, word(a[i:i+4]), word(b[i:i+4]), word(q[i:i+4])
        yield 13, 0, 0, sum(q)
        if n >= 4:
            # Replace one table between capture and reduction. Others stay live.
            slot = (7*n) % 16
            tables[slot] = values(256)
            yield from load(slot, tables[slot])
        for slot, table in enumerate(tables):
            yield 14, slot, 0, sum(table[x+128] for x in q)
        yield 13, 0, 0, sum(q)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vectors', type=Path, help='optional four-column hex op lhs rhs expected')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        hw = ['NPU', 'npu_norm4', 'npu_requant', 'npu_gemm_v1', 'npu_pe_9x9', 'npu_sa_8x8']
        subprocess.run(['iverilog', '-g2012', '-Wall', '-s', 'norm_tb', '-o', 'sim',
                        HERE/'norm_tb.sv', *(HW/(s+'.v') for s in hw)], cwd=folder, check=True)
        path = folder/'vectors.txt'
        with path.open('w') as f:
            for count, row in enumerate(test_vectors(), 1):
                print(*(f'{x & 0xffffffff:08x}' for x in row), file=f)
        def replay(count):
            subprocess.run(['vvp', 'sim', f'+count={count}'], cwd=folder, check=True, timeout=600)
        replay(count)
        if args.vectors:
            with path.open('w') as f, args.vectors.open() as src:
                count = 0
                for count, line in enumerate(src, 1):
                    fields = [int(x,16) for x in line.split()]
                    if len(fields)!=4 or not all(0<=x<2**32 for x in fields) or fields[0]>127:
                        raise ValueError(f'bad trace at line {count}')
                    print(*(f'{x:08x}' for x in fields),file=f)
            replay(count)


if __name__ == '__main__':
    main()
