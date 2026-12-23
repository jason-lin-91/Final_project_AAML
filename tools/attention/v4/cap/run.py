"""Simulate v1 for 125 rows at full K, with and without M chunking."""
import argparse
from pathlib import Path
import random
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HW = HERE.parents[3] / 'Platform/hw/srcs'
M, N, K = 125, 13, 2048
A, B, C, BIAS = 0xffc, 0x41004, 0x49ffc, 0x4b000
LDC = 16
SCALE = 0x5a5a0000
SHIFT = 12


def requantize(v):
    prod = v * SCALE
    # gemmlowp SRDHM uses truncation toward zero, then signed rounding by 2^SHIFT.
    adj = prod + ((1 << 30) if prod >= 0 else 1 - (1 << 30))
    high = (abs(adj) >> 31) * (-1 if adj < 0 else 1)
    y = ((abs(high) + (1 << (SHIFT-1))) >> SHIFT) * (-1 if high < 0 else 1)
    return max(-128, min(127, y+3)) & 255


def write_words(path, data):
    with path.open('w') as f:
        for i in range(0, len(data), 4):
            f.write(data[i:i+4][::-1].hex() + '\n')


def fixture(path):
    rng = random.Random(254)
    a = [[rng.randrange(-128, 128) for _ in range(K)] for _ in range(M)]
    b = [[rng.randrange(-128, 128) for _ in range(K)] for _ in range(N)]
    bias = [rng.randrange(-80000, 80000) for _ in range(N)]
    ram = bytearray([0xa5]) * (BIAS + N*4)
    for base, rows in ((A, a), (B, b)):
        ram[base:base+len(rows)*K] = bytes(v & 255 for row in rows for v in row)
    ram[BIAS:] = b''.join(v.to_bytes(4, 'little', signed=True) for v in bias)
    write_words(path/'ram.hex', ram)
    out = ram[C:C+M*LDC]
    for i, row in enumerate(a):
        for j, col in enumerate(b):
            d = sum((x+7)*(y-5) for x, y in zip(row, col)) + bias[j]
            out[i*LDC+j] = requantize(d)
    write_words(path/'expected.hex', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', action='store_true',
                        help='require the uncorrected controller to fail at 256 KiB')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        fixture(path)
        controller = HW/'npu_gemm_v1.v'
        if args.before:
            ref = '3e32491202170a810f4503caf7e7bfd4fbf3a792'
            print('Baseline', ref, flush=True)
            original = subprocess.check_output(
                ['git', 'show', ref+':Platform/hw/srcs/npu_gemm_v1.v'], cwd=HERE)
            controller = Path('old.v')
            (path/controller).write_bytes(original)
        for kib in ((256,) if args.before else (64, 256, 128)):
            subprocess.run(['iverilog', '-g2012', '-Wall', '-s', 'cap_tb',
                            '-Pcap_tb.CAP='+str(kib*1024), '-o', 'sim',
                            HERE/'cap_tb.sv', controller, HW/'npu_pe_9x9.v',
                            HW/'npu_sa_8x8.v', HW/'npu_requant.v'], cwd=path, check=True)
            if args.before:
                proc = subprocess.run(['vvp', 'sim'], cwd=path, timeout=180, text=True,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                print(proc.stdout.strip().replace(str(HERE)+'/', ''))
                if proc.returncode == 0 or 'A bank/address mismatch at word 0' not in proc.stdout:
                    raise RuntimeError('missing original address failure')
            else:
                subprocess.run(['vvp', 'sim'], check=True, cwd=path, timeout=180)


if __name__ == '__main__':
    main()
