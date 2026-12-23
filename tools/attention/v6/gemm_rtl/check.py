"""Exercise both SET_CTRL[4] settings of the same GEMM RTL, without a board.

Reuse V5's pinned AXI testbench, signed C++ oracle and fixtures. Compare all
traffic and cycles with the archived serial and overlapped implementations.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
HW = HERE.parents[3] / 'Platform/hw/srcs'
ARCHIVE = HERE.parents[1] / 'evidence/v5/experiments.tar.gz'
MODULES = ['npu_gemm_v1.v', 'npu_pe_9x9.v', 'npu_sa_8x8.v', 'npu_requant.v']
EXTRA = {
    # M, N, K, padding, bias, seed, extra B delay, periodic stalls, AXI fault
    'expand16_d32': (125, 16, 512, 0, 1, 23, 32, 0, 0),
    'shrink16_d32': (125, 16, 2048, 0, 1, 24, 32, 0, 0),
    'late_bresp': (125, 16, 512, 0, 1, 23, 96, 1, 3),
    'mixed_stalls': (59, 125, 64, 0, 0, 92, 32, 1, 0),
    'one_tile': (8, 9, 63, 4, 0, 3, 32, 1, 2),
}


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def replace(src, old, new):
    check(src.count(old) == 1, old)
    return src.replace(old, new)


def bench(src):
    # PIPE selects the write monitor for the independent AXI writer.
    # Overlap itself is selected by a normal CFU command at simulation time.
    src = replace(src, 'integer delay, mode, fault, seed;',
                  'integer delay, mode, fault, seed, use_overlap;')
    src = replace(src, 'if (dut.busy_r) begin', '''if (dut.busy_r) begin
      if (dut.job_overlap !== use_overlap[0]) $fatal(1,"job mode not latched");''')
    return replace(src, '''    send(9,HAS_BIAS?5:7,0);
    send('h10,0,0);''', '''    if (!$value$plusargs("enable=%d",use_overlap)) $fatal(1,"missing enable");
    send(9,(HAS_BIAS?5:7) | (use_overlap << 4),0);
    send('h10,0,0);
    // While the job runs, configure the opposite mode for a future START.
    send(9,(HAS_BIAS?5:7) | ((1-use_overlap) << 4),0);
    if (!dut.busy_r || dut.reg_ctrl[4] !== ~use_overlap[0])
      $fatal(1,"test did not change SET_CTRL during busy");''')


def simulate(base, name, case, expected):
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        d = Path(tmp)
        subprocess.run([base/'fixture', *map(str, case[:6])], cwd=d, check=True)
        (d/'ram.hex').write_bytes(b''.join((d/(k+'.hex')).read_bytes()
                                            for k in ['a', 'b', 'c', 'bias']))
        stimuli = [f + ' ' + hashlib.sha256((d/f).read_bytes()).hexdigest()
                   for f in ['ram.hex', 'expected.hex']]
        params = ['-Pwrite_tb.'+key+'='+str(val)
                  for key, val in zip(['M', 'N', 'K', 'PAD', 'HAS_BIAS'], case)]
        subprocess.run(['iverilog', '-g2012', '-Wall', '-DPIPE', '-s', 'write_tb',
                        '-o', 'sim', *params, base/'write_tb.sv',
                        *(HW/f for f in MODULES)], cwd=d, check=True)
        args = ['+'+k+'='+str(v) for k, v in zip(['delay', 'mode', 'fault'], case[6:])]
        results = []
        lines = []
        for enabled in [0, 1]:
            p = subprocess.run(['vvp', 'sim', *args, '+enable='+str(enabled)], cwd=d,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, timeout=720)
            matches = re.findall(r'^PASS .+$', p.stdout, re.M)
            check(p.returncode == 0 and len(matches) == 1, (name, enabled, p.stdout))
            line = matches[0]
            if name in expected:
                check(stimuli + [line] == expected[name][enabled], (name, enabled, line))
            results.append({k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)})
            lines.append(f'{name} enable={enabled} {line}')
        off, on = results
        check(off['overlap'] == off['blocked'] == 0, name)
        for key in off.keys() - {'cycles', 'overlap', 'blocked'}:
            check(off[key] == on[key], (name, key))
        if case[0] > 8:
            check(on['overlap'] > 0 and on['cycles'] < off['cycles'], name)
        else:
            check(on == off, name)
        if name == 'late_bresp':
            check(on['blocked'] > 0, name)
        return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='include full FFN shapes')
    parser.add_argument('-j', type=int, default=3)
    args = parser.parse_args()
    raw = ARCHIVE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(digest == 'd2d350482ef157c13434905690cbddd0731b4d33fa17a5e3666157aec4c45711',
          'V5 archive drift')
    print('archive', digest)
    for module in MODULES:
        print(module, hashlib.sha256((HW/module).read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as t:
            def text(name):
                return t.extractfile('rtl/'+name).read().decode()
            cases = next(ast.literal_eval(n.value) for n in ast.parse(text('run.py')).body
                         if isinstance(n, ast.Assign) and n.targets[0].id == 'cases')
            check(len(cases) == 16, 'V5 case count')
            if not args.full:
                for key in ('expand', 'shrink'):
                    del cases[key]
            expected = {}
            for name in cases:
                path = next(k for k in ('smoke', 'rest', 'full')
                            if 'rtl/'+k+'/'+name+'-base.log' in t.getnames())
                expected[name] = [text(f'{path}/{name}-{suffix}.log').splitlines()
                                  for suffix in ('base', 'overlap')]
            (work/'write_tb.sv').write_text(bench(text('write_tb.sv')))
            (work/'fixture.cc').write_text(text('fixture.cc'))
        subprocess.run(['c++', '-std=c++17', '-O3', '-o', 'fixture', 'fixture.cc'],
                       cwd=work, check=True)
        todo = {**EXTRA, **cases}
        with ThreadPoolExecutor(max_workers=args.j) as pool:
            def run(name):
                return simulate(work, name, todo[name], expected)
            for lines in pool.map(run, todo):
                print(*lines, sep='\n', flush=True)
        print(f'PASS {len(todo)} paired simulations on one RTL, '
              f'{len(cases)} match both archived schedules exactly.')


if __name__ == '__main__':
    main()
