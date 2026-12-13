#!/usr/bin/env python3
"""Exercise staged board instrumentation on a native host with zero cycle counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from board_suite import CONFIGS, PC, ROOT, compare, stage
from pc_suite import CC, CXX

# Replace only target startup, UART menu, and linker-embedded model storage.
# The model bytes, profile, perf functions, operator hooks and runner are staged.
MAIN = """#include <cstdio>
#include "menu.h"
#include "tflm_runner.h"
alignas(16) unsigned char g_model[MODEL_SIZE];
int g_model_len = MODEL_SIZE;
void menu_run(const Menu*) {}
int main() {
  FILE* f = fopen("models/bert_medium_int8.tflite", "rb");
  if (!f || fread(g_model, 1, MODEL_SIZE, f) != MODEL_SIZE) return 1;
  fclose(f);
  tflm_run_inference();
  return 0;
}
"""


def run(tree, logs, jobs, scalar):
    sw = tree / 'Platform/sw'
    build = tree / 'Platform/build/sw'
    subprocess.run(['make', 'config', 'prepare-src'], cwd=sw, check=True)
    dry = subprocess.check_output(['make', '-n', 'link-binary'], cwd=sw, text=True)
    flags = {}
    for unit, key in [('app/board_trace.cc', 'app'), ('/micro_graph.cc', 'tflm')]:
        line, = [s for s in dry.splitlines() if unit + ' -o' in s and ' -c ' in s]
        args = shlex.split(line)
        if args.count('-include') != 1 or args[args.index('-include') + 1] != 'board_options.h':
            raise RuntimeError(f'project.mk flags missing in {unit}')
        flags[key] = args[args.index('-include'):args.index('-c')]
    print('Checked make -n app and TFLM flags', tree.name, flush=True)

    generated = build / 'generated'
    generated.mkdir(exist_ok=True)
    (generated / 'model_data.h').write_text('extern unsigned char g_model[]; extern int g_model_len;\n')
    size = (sw / 'models/bert_medium_int8.tflite').stat().st_size
    main = generated / 'host.cc'
    main.write_text(MAIN.replace('MODEL_SIZE', str(size)))
    src = build / 'src'
    exclude = re.compile(r'_test\.cc$|_benchmark\.cc$|arc_mli|ethosu|/tools/|/examples/|'
                         r'/fft2d/|/testdata/|_test_common\.cc$|/test_helper|'
                         r'mock_micro_graph\.cc$|kernel_runner\.cc$|all_ops_resolver\.cc$')
    files = [p for p in sorted(src.rglob('*')) if p.suffix in ('.c', '.cc')
             and not exclude.search(str(p.relative_to(src)))]
    files += [src / 'third_party/fft2d/fft4g.c', main, sw / 'app/tflm_runner.cc',
              sw / 'app/board_trace.cc', sw / 'app/perf.cc', sw / 'app/software_cfu.cc',
              sw / 'app/model_io.cc', sw / 'models/bert_stream_fe_profile.cc',
              sw / 'project/tflm_ops.cc'] + sorted((sw / 'app').glob('gemm_*.cc'))

    def compile_unit(item):
        i, path = item
        obj = build / f'host-{i}.o'
        cmd = CXX + ['-std=c++11', '-fno-rtti', '-fno-exceptions']
        cmd += flags['tflm' if src in path.parents else 'app']
        if scalar:
            cmd.append('-DGM_SCALAR_ONLY=1')
        if path.suffix == '.c':
            cmd = CC + ['-std=c11'] + [arg for arg in cmd if arg.startswith('-I')]
        subprocess.run(cmd + ['-O3', '-ffp-contract=off', '-c', path, '-o', obj], cwd=sw, check=True)
        return obj

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = list(pool.map(compile_unit, enumerate(files)))
    subprocess.run(CXX + objects + ['-o', build / 'host'], cwd=sw, check=True)
    log = logs / (tree.name + '.log')
    with log.open('w') as f:
        subprocess.run([build / 'host'], cwd=sw, stdout=f, stderr=subprocess.STDOUT, check=True)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', choices=CONFIGS, default='all')
    parser.add_argument('--pc', type=Path, default=PC)
    parser.add_argument('--dump', type=int, nargs=2)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--scalar', action='store_true', help='force the portable mock compute path')
    parser.add_argument('--out', type=Path, default=ROOT / 'Platform/build/gemm-board/host')
    args = parser.parse_args()
    logs = args.out.resolve()
    logs.mkdir(exist_ok=True, parents=True)
    (ROOT / 'Platform/build').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / 'Platform/build') as tmp:
        args.out = Path(tmp) / 'stage'
        stage(args)
        metadata = json.loads((args.out / 'manifest.json').read_text())
        metadata.update(target='host', scalar=args.scalar,
                        compiler=subprocess.check_output(CXX + ['--version'], text=True))
        (logs / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
        args.host = True
        args.reference = run(args.out / 'reference', logs, args.jobs, args.scalar)
        args.candidate = run(args.out / 'candidate', logs, args.jobs, args.scalar)
        return compare(args)


if __name__ == '__main__':
    raise SystemExit(main())
