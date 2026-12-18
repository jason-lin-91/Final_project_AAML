#!/usr/bin/env python3
"""RAM-only stock TFLM graph experiment. Run after tools/attention/verify.py."""
import argparse
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import verify as v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, choices=(0, 1, 3, 5), default=3,
                        help='paired five-input host timings after all 25 comparisons')
    args = parser.parse_args()
    v.check_inputs()
    trace = v.BUILD/'v1.trace'
    expected = '82d7797ec4a8b870e708a16613cdd0d00d26972ae7a45db8930d221e1591dcc6'
    v.check(v.digest(v.MODEL) == '8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a',
            'unproved model')
    v.check(trace.is_file() and v.digest(trace) == expected, 'run verify.py for a clean v1 trace')
    proof = (v.HERE/'evidence/proof.log').read_text()
    v.check('Model SHA256 ' + v.digest(v.MODEL) in proof and
            'MASK op0..4 both input bits 0,1 -> signed byte 127' in proof and
            'PASS graph + 8x256 score inputs + 6x31876 V sums + first-row closure' in proof,
            'missing graph and mask proof')
    for layer in (0, 2, 3, 5, 6, 7):
        v.check(re.search(rf'^L={layer} .*runs=\[-128\.\.127\]=127 .*p=-126 .*exact_sums=31876$',
                          proof, re.M), 'unproved layer')
    objects = [p for p in sorted((v.BUILD/'common').glob('*.o'))
               if not p.name.endswith(('-tflm_runner.o', '-perf.o'))]
    v.check(objects, 'missing verify.py common objects')
    print('Host-only stock v1 kernels USE_NPU=0. RAM graph only. No model output.')
    print('Model SHA256', v.digest(v.MODEL))
    print('Trace SHA256', expected)
    print('Host', subprocess.check_output(['uname', '-sm'], text=True).strip(),
          subprocess.check_output(['c++', '--version'], text=True).splitlines()[0])
    print('Flags', *[s for s in v.FLAGS if not s.startswith('-I')], flush=True)
    folder = v.BUILD/'v2/graph'
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        exe = Path(tmp)/'graph_trial'
        subprocess.run([*v.CXX, *v.FLAGS, v.HERE/'graph_trial.cc', v.SW/'project/tflm_ops.cc',
                        *objects, '-o', exe], cwd=v.ROOT, check=True)
        p = subprocess.Popen([exe, v.MODEL, trace, str(args.rounds)], cwd=v.ROOT, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        lines = []
        for line in p.stdout:
            print(line, end='', flush=True)
            lines.append(line)
        rc = p.wait()
        v.check(rc == 0, f'graph trial exit {rc}')
    body = ''.join(lines)
    v.checker(body, 1 + 2*args.rounds)
    rows = re.findall(r'^GRAPH_COMPARE sample=(\d+) ops=292 constants=6 bytes=(\d+)$', body, re.M)
    v.check([int(s) for s, n in rows] == list(range(25)) and len({n for s,n in rows}) == 1,
            'missing retained comparisons')
    v.check_inputs()
    v.check(v.digest(trace) == expected, 'reference changed')
    if args.rounds:
        medians = []
        for name in ('original', 'pruned'):
            times = re.findall(rf'^TIME graph={name} round=(\d+) invoke_sum_us=(\d+)$', body, re.M)
            v.check([int(i) for i,t in times] == list(range(args.rounds)), 'timing coverage')
            medians.append(statistics.median(int(t) for i,t in times))
        print('Mac Invoke only, medians of five-call sums in us:',
              *medians, f'ratio={medians[0]/medians[1]:.4f}x')
    print('PASS v1 vs RAM graph, 25 x 292 retained outputs and 25 x 6 replacement constants')


if __name__ == '__main__':
    main()
