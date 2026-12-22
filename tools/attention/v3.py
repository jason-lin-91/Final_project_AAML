#!/usr/bin/env python3
"""Regression checks after experiments.py. Use existing Mac common objects."""
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import verify as v
import experiments as exp

OLD = '54d4695fe79dbc2d9a72e29148e9fa5596f9ebaf'
NAME = '-'.join(exp.ALL)
flags = ['-DATTENTION_'+x+'=1' for x in exp.ALL] + [f'-DMODEL_SIZE={v.MODEL.stat().st_size}']
common = sorted((v.BUILD/'common').glob('*.o'))
project = v.SW/'project'


def faults():
    binary = v.BUILD/('audit-'+NAME+'-probe')
    for i in range(1, 17):
        code = [0x400, 0x100, 0x200, 1][(i-1) % 4]
        value = f'{i}:0x{code:x}'
        cmd = [binary,v.MODEL,exp.TRACE,'compare','1','-1']
        result = subprocess.run(cmd, env=dict(os.environ, ATTENTION_ISA_FAULT=value),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        text = result.stdout
        print(value, 'rc', result.returncode, text, flush=True)
        op = 70 if i <= 8 else 196
        v.check(result.returncode == 2 and f'ISA_FAULT command={i} status=0x{code:x} ' in text
                and f'ERROR sample=0 op={op} invoke' in text
                and not re.search('TRACE_OK|FIRST_DIFF|ISA_PROBE', text), 'status guard')
    print('PASS 16 status errors, stopped at the corresponding projection')


def mixed(tmp):
    for fp in ([], ['-ffp-contract=fast']):
        obj = tmp/'norm.o'
        unit_flags = [f for f in v.FLAGS if not f.startswith('-ffp-contract')]
        audit = [*flags, '-DATTENTION_AUDIT=1']
        print('Mixed TU regression', fp or ['Clang default'], flush=True)
        subprocess.run([*v.CXX,*unit_flags,*fp,*audit,'-c',project/'attention_norm.cc','-o',obj],
                       check=True)
        exe = tmp/'mixed'
        sources = [project/(x+'.cc') for x in
                   ('attention','attention_layout','attention_lut','tflm_ops')]
        subprocess.run([*v.CXX,*v.FLAGS,*audit,*sources,v.HERE/'audit.cc',obj,*common,
                        '-o',exe], check=True)
        body = subprocess.check_output([exe,v.MODEL,exp.TRACE,'compare','25','51'],text=True)
        print(body, flush=True)
        exp.verify_trace(body, exp.ALL)
    print('PASS default and fast contraction, both against uncontracted v1, 25 samples')


def paired(tmp):
    # Same app, model, kernel objects, flags and timing harness on both sides.
    files = [p.name for p in project.glob('attention*')] + ['tflm_ops.cc', 'tflm_ops.h']
    for name in files:
        rel = (project/name).relative_to(v.ROOT)
        (tmp/name).write_bytes(subprocess.check_output(['git','show',f'{OLD}:{rel}'],cwd=v.ROOT))
    old, new = tmp/'v2', v.BUILD/('timing-'+NAME)
    sources = [tmp/name for name in files if name.endswith('.cc')]
    subprocess.run([*v.CXX,'-I'+str(tmp),*v.FLAGS,*flags,'-DATTENTION_AUDIT=0',
                    *sources,v.HERE/'timing.cc',*common,'-o',old],check=True)
    print('BASE',OLD,'old',v.digest(old),'new',v.digest(new))
    savings = []
    for i in range(8):
        times = {}
        for binary in ([old,new] if i%2 == 0 else [new,old]):
            body = subprocess.check_output([binary,v.MODEL], text=True)
            v.checker(body)
            calls = re.findall(r'^HOST_INVOKE_US (\d+) (\d+)$',body,re.M)
            v.check([s for s,_ in calls]==list('01234'), 'public order')
            times[binary] = sum(int(t) for _,t in calls)
            print('ROUND',i,'old' if binary==old else 'new', body, flush=True)
        savings.append(100*(1-times[new]/times[old]))
    print('PAIRED savings_pct', savings, 'median', statistics.median(savings),
          'wins',sum(s>0 for s in savings))


if __name__ == '__main__':
    v.check_inputs()
    v.check(v.digest(exp.TRACE)==exp.TRACE_HASH and len(common)==151,'run experiments.py first')
    with tempfile.TemporaryDirectory(dir=v.BUILD) as td:
        faults()
        mixed(Path(td))
        paired(Path(td))
    v.check_inputs()
    print('PASS v3 Mac tests')
