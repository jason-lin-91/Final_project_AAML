#!/usr/bin/env python3
"""Run after verify.py, or use --build to compile the common v1 objects first."""
import argparse
import subprocess
import sys

sys.dont_write_bytecode = True
import verify as v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    v.check_inputs()
    objects = v.kernels(4) if args.build else sorted((v.BUILD/'common').glob('*.o'))
    v.check(sum(p.name.endswith('-batch_matmul.o') for p in objects) == 1,
            'Run proof.py --build to generate v1 kernel objects')
    # Include the unmodified BMM translation unit in the probe so the private
    # quantization struct is visible. No duplicate symbols or ABI casts.
    objects = [p for p in objects if not p.name.endswith(
        ('-batch_matmul.o', '-tflm_runner.o', '-perf.o', '-model_io.o', '-bert_stream_fe_profile.o'))]
    exe = v.BUILD/'proof'
    subprocess.run([*v.CXX, *v.FLAGS, v.HERE/'proof.cc', *objects, '-o', exe],
                   cwd=v.ROOT, check=True)
    print('Stock v1 host kernels USE_NPU=0. Synthetic inputs only.', flush=True)
    print('Model SHA256', v.digest(v.MODEL), flush=True)
    subprocess.run([exe, v.MODEL], cwd=v.ROOT, check=True)


if __name__ == '__main__':
    main()
