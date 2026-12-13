#!/usr/bin/env python3
"""Offline Linux/GCC replay inside the container started by linux.sh."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

WORK = Path('/work')
TEMP = Path('/tmp/replay')
SRC = TEMP/'src'
BASE = TEMP/'baseline'
SCALAR = 'pure,off,int8,tile,handoff,fast64,fastall,wide,mix,portable,all,chain,lanes,resident,stream'
NEON = 'wide,fast64,mix,portable,all'


def run(*cmd, **kw):
    print('$', *cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


def copy_checks(pc, out):
    out.mkdir()
    with tarfile.open(out/'profiles.tar.gz', 'w:gz') as profiles:
        for path in sorted(pc.iterdir()):
            if path.name.endswith('-host.csv'):
                profiles.add(path, arcname=path.name)
            else:
                shutil.copyfile(path, out/path.name)


def suite(out, configs, cases, flag):
    import pc_suite as pc
    # Only redirect the archive lookup. The original compiler, checker, graph
    # hooks and model in both source archives stay untouched.
    pc.reference_tree = lambda: BASE
    pc.CC, pc.CXX = ['gcc', flag], ['g++', flag]
    sys.argv = ['pc_suite.py', '--out', str(out), '--configs', configs,
                '--cases', str(cases), '--jobs', '5', '--parallel', '2']
    print('compiler:',pc.CXX, 'suite:',sys.argv, flush=True)
    try:
        if pc.main() != 0:
            raise RuntimeError(f'failed: {out}')
    finally:
        if out.exists():
            copy_checks(out, WORK/out.name)


def check():
    scalar = '-DGM_SCALAR_ONLY=1'
    neon = '-march=armv8.2-a+dotprod'
    suite(TEMP/'scalar25', SCALAR, 25, scalar)
    suite(TEMP/'check', 'pure,off,int8,tile', 5, scalar)
    # Keep only the exact timing inputs between containers. Exclude all objects.
    cache = SRC/'Platform/build/gemm-suite'
    trace = cache/'traces'/(TEMP/'check/trace_id.txt').read_text().strip()
    with tarfile.open(WORK/'timing-inputs.tar', 'w') as bundle:
        for path in [TEMP/'check', cache/'release/pure/suite', cache/'release/candidate/suite',
                     trace/'outputs.bin', trace/'digests']:
            bundle.add(path, arcname=str(path.relative_to(TEMP)))
    suite(TEMP/'neon25', NEON, 25, neon)
    if (TEMP/'scalar25/reference.csv').read_bytes() != (TEMP/'neon25/reference.csv').read_bytes():
        raise RuntimeError('scalar and NEON reference manifests differ')
    print('PASS identical scalar and NEON 25-case reference manifests')
    run('bash', WORK/'l3.sh', TEMP, env=dict(os.environ, CXX='g++'))
    shutil.copyfile(TEMP/'l3.log', WORK/'l3.log')


def main(stage):
    print(platform.platform())
    run('gcc', '--version')
    run('g++', '--version')
    run('sha256sum', '-c', 'inputs.sha256', cwd=WORK)
    TEMP.mkdir()
    SRC.mkdir()
    BASE.mkdir()
    run('tar', 'xf', WORK/'source.tar', '-C', SRC)
    sys.path.insert(0, str(SRC/'tools/gemm'))
    if stage == 'check':
        run('tar', 'xf', WORK/'baseline.tar', '-C', BASE)
        check()
    elif stage == 'time':
        run('tar', 'xf', WORK/'timing-inputs.tar', '-C', TEMP)
        try:
            run('python3', '-B', '-u', WORK/'measure.py', TEMP)
        finally:
            if (TEMP/'timing').exists():
                shutil.copytree(TEMP/'timing', WORK/'timing')
    else:
        raise ValueError(stage)
    print('PASS',stage)


if __name__ == '__main__':
    main(sys.argv[1])
