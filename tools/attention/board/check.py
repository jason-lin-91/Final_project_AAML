#!/usr/bin/env python3
"""Validate a raw board.log from once.sh, using only the standard library."""
from pathlib import Path
import hashlib
import re
import sys
import subprocess

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

log = Path(sys.argv[1])
root = Path(__file__).resolve().parents[3]
data = log.read_bytes()
text = data.decode('utf-8', errors='replace').replace('\r','')
source = re.findall(r'^Source commit ([a-f0-9]{40})$',text,re.M)
require(len(source)==1, 'source')
def at_commit(file):
    return subprocess.check_output(['git','show',source[0]+':'+file],cwd=root)
config = at_commit('Platform/sw/app/platform_config.h')
hz = int(re.search(rb'#define PLATFORM_CLOCK_HZ (\d+)u',config)[1])
digest = hashlib.sha256(at_commit('Platform/sw/models/bert_medium_int8.tflite')).hexdigest()
require('embedded model SHA256 '+digest in text, 'firmware model hash')
require(text.count('main> t')==1 and text.count('STAGE complete')==1, 'menu/exit')
require(text.count('Total PASS: 5\nTotal FAIL: 0')==1, 'checker summary')
require(text.count('Total for 5 samples:')==1, 'missing or duplicate summary')
for name in ('FIXED','LUT','TAIL','LAYOUT','NORM'):
    require('-DATTENTION_'+name+'=1' in text, name)
require('make option USE_SOFTWARE_CFU=0' in text and '-DUSE_NPU=1' in text, 'NPU')
for unit in ('attention_layout.cc','attention_norm.cc','tflm_ops.cc','reduce_common.cc'):
    lines = [line for line in text.splitlines() if ' -c ' in line and '/'+unit+' ' in line]
    require(lines and all('-ffp-contract=off' in line for line in lines), unit)
run = text.split('main> t')[1].split('main>')[0]
require('[FAIL]' not in run and 'Invoke failed' not in run, 'invoke or result failed')
require(re.findall(r'Running Test Case (\d+)',run)==list('01234'),'sample order')
require(re.findall(r'\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.',run)==list('01234'),'golden')
require(re.findall(r'^Output\[(\d+)\]: .*\[PASS\]$',run,re.M)==list('01'*5),'output count')
rows = re.findall(r'^Cycles: (\d+)\nTime \((\d+) Hz\): (\d+) ms$',run,re.M)
require(len(rows)==6 and re.search(r'Total for 5 samples:\s+Cycles: '+rows[-1][0]+r'\n',run),'cycles')
cycles = [int(row[0]) for row in rows]
require(sum(cycles[:5])==cycles[5], 'sum')
print('source', source[0], 'log_sha256', hashlib.sha256(data).hexdigest())
for i,(count,freq,ms) in enumerate(rows):
    require(int(freq)==hz and int(ms)==int(count)*1000//hz, 'time mismatch')
    print('total' if i==5 else f'public_test_{i} PASS', count, f'{int(count)/hz:.6f}s')
print('clock_hz',hz)
