#!/usr/bin/env python3
"""Replay the pre-fix lifecycle and log-identity failures in a private checkout."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[2]
rev = '9c7c49134a853b80d116131ead5d10c6efea70f6'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity-only', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        src = path/'tools/gemm'
        paths = ['tools/gemm/*.py','tools/gemm/evidence/guard/scalar','tools/gemm/evidence/mock-pc/reference.csv']
        if not args.identity_only:
            paths += ['Platform/sw','tflite-micro','tools/gemm/suite_main.cc','tools/gemm/baseline_inputs.sha256']
        archive = path/'before.tar'
        subprocess.run(['git','archive','-o',archive,rev,*paths],cwd=root,check=True)
        subprocess.run(['tar','xf',archive],cwd=path,check=True)
        pair = src/'evidence/guard/scalar'
        raw = (pair/'candidate.log').read_text()
        import re
        for tag, change in [('dirty',raw.replace('overlay_dirty=0','overlay_dirty=1')),
                            ('head',re.sub('overlay_head=[0-9a-f]{40}','overlay_head='+'f'*40,raw))]:
            assert change != raw
            print('mutated',tag,flush=True)
            (path/'changed.log').write_text(change)
            subprocess.run([sys.executable,'-B',src/'board_suite.py','compare','--host',
                            pair/'reference.log',path/'changed.log'],cwd=path,check=True)
        if args.identity_only:
            return
        main = src/'suite_main.cc'
        main.write_text(main.read_text().replace('    gemm::begin_sample(sample);',
                                                '    if (!sample) gemm::begin_sample(sample);'))
        env = dict(os.environ, GIT_DIR=subprocess.check_output(
            ['git','rev-parse','--absolute-git-dir'],cwd=root,text=True).strip(), GIT_WORK_TREE=str(path))
        run = subprocess.run([sys.executable,'-B',src/'pc_suite.py','--cases','5','--configs','handoff',
                              '--out',path/'check'],cwd=path,env=env)
        body = (path/'check/handoff.log').read_text()
        print(body)
        if run.returncode == 0 or 'GEMM_ERROR driver sample=0 op=17 FC index' not in body:
            raise RuntimeError('expected failure was not reproduced')


if __name__ == '__main__':
    main()
