"""Icarus simulation of the integrated NPU top. Use --smoke for built-in tests only."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HW = ROOT / 'Platform/hw/srcs'
VECTOR = ROOT / 'Platform/build/attention/v4/vectors.txt'


def read_vectors(path, output):
    h = hashlib.sha256()
    counts = Counter()
    with path.open('rb') as fin, output.open('wb') as fout:
        for ix, line in enumerate(fin, 1):
            fields = line.split()
            if (len(fields) != 4 or not all(re.fullmatch(b'[0-9A-Fa-f]{1,8}', f) for f in fields)
                    or int(fields[0], 16) > 127):
                raise ValueError(f'invalid vector on line {ix}')
            counts[int(fields[0], 16)] += 1
            h.update(line)
            fout.write(line)
    print('SHA256', h.hexdigest(), 'vectors.txt', flush=True)
    print('Op counts', sorted(counts.items()), flush=True)
    folder = path.resolve().parent
    if (folder.parent == VECTOR.parent.parent and path.name == 'vectors.txt' and
            folder.name in ('v4', 'v4-all', 'v4-embed', 'v4-embed-all')):
        full = folder.name.endswith('-all')
        chains = 15 if 'embed' in folder.name else 14
        # pairs.inc picks one block per RHS and all 64 blocks for four
        # boundary RHS bytes. Each chain loads four modes.
        expected = {0: 1, 1: chains*4, 2: chains*4, 3: chains*3*256}
        expected.update({op: chains*(16384 if full else 256+4*63) for op in range(8, 12)})
        if dict(counts) != expected:
            raise ValueError('truncated or unexpected pairs.inc instruction coverage')
    return sum(counts.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument('--smoke', action='store_true')
    choice.add_argument('--vectors', type=Path, default=VECTOR)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ['vvp', 'sim']
        if not args.smoke:
            count = read_vectors(args.vectors, Path(tmp)/'vectors.txt')
            cmd.append(f'+rows={count}')
        subprocess.run(['iverilog', '-g2012', '-Wall', '-s', 'packed_tb', '-o', 'sim',
                        HERE/'packed_tb.sv', HW/'NPU.v', HW/'npu_norm4.v', HW/'npu_requant.v',
                        HW/'npu_gemm_v1.v', HW/'npu_pe_9x9.v', HW/'npu_sa_8x8.v'],
                       cwd=tmp, check=True)
        subprocess.run(cmd, cwd=tmp, check=True, timeout=600)


if __name__ == '__main__':
    main()
