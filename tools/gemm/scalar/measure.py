#!/usr/bin/env python3
"""Independent scalar host comparison. Run after build.sh, with other workloads quiescent."""
from collections import Counter
import csv
import datetime
import json
import platform
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

root = Path(sys.argv[1]).resolve()
src, pc, dest = root/'src', root/'check', root/'timing'
sys.path.insert(0, str(src/'tools/gemm'))
sys.dont_write_bytecode = True
from host_bench import checked_binaries, order_for, save
from pc_suite import BASE, CACHE, MODEL, official_ok, digest
configs = ['pure', 'off', 'int8', 'tile']
rounds = 4

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def profile(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def sequence(rows):
    return [(int(r['sample']),int(r['op']),r['kind']) for r in rows]

def validate(log, name):
    require(official_ok(log, 5), name+' checker/trace')
    banners = [s.split()[:2] for s in log.splitlines() if s.startswith('config=')]
    require(banners == [['config='+name, 'cases=5']], name+' config')
    dispatch = [s for s in log.splitlines() if s.startswith('GEMM ')]
    require(len(dispatch) == (0 if name == 'pure' else 5), name+' row count')
    for i,line in enumerate(dispatch):
        fields = [x.split('=') for x in line.split()[1:]]
        counts = {k:int(v) for k,v in fields}
        require(len(counts) == len(fields) and counts.pop('sample') == i, name+' dispatch sample')
        if name == 'off':
            require(not any(counts.values()), 'off dispatched')
        else:
            expected = dict(fc=50,bmm=16,commands=6161,macs=3273991168,avoided_macs=0,
                            loads=0,skip=0,partial=0,plan_calls=0,direct=0,folded=0,
                            scans=0,ffn_pairs=0,qkv_fills=0,qkv_hits=0)
            require(all(counts[k] == v for k,v in expected.items()), name+' dense work')
            require((counts['post_bytes'] > 0) == (name == 'tile'), name+' postprocessing')

def run(i, position, name, exe):
    stem = f'{i}-{name}'
    logfile, csvfile = dest/(stem+'.log'), dest/(stem+'-host.csv')
    cmd = list(map(str, [exe, MODEL, trace, csvfile, name, 5]))
    with logfile.open('w') as f:
        f.write('$ '+shlex.join(cmd)+'\n')
        f.flush()
        start = time.perf_counter_ns()
        result = subprocess.run(cmd, cwd=src, stdout=f, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter_ns() - start
    require(result.returncode == 0, str(logfile))
    validate(logfile.read_text(),name)
    rows = profile(csvfile)
    require(sequence(rows) == op_table, stem+' profile sequence')
    bykind = Counter()
    for r in rows:
        bykind[r['kind']] += int(r['host_ns'])
    fc,bmm = bykind['FULLY_CONNECTED'],bykind['BATCH_MATMUL']
    row = dict(iteration=i,position=position,config=name,exit=result.returncode,fc_ns=fc,bmm_ns=bmm,
               gemm_ns=fc+bmm,ops_ns=sum(bykind.values()),process_ns=elapsed)
    print(utc(), row, flush=True)
    return row

require(CACHE == src/'Platform/build/gemm-suite', 'wrong cache')
trace = CACHE/'traces'/(pc/'trace_id.txt').read_text().strip()/'outputs.bin'
require(digest(trace) == (trace.parent/'digests').read_text()[:64], 'bad reference trace')
require(official_ok((pc/'reference.log').read_text(),5), 'reference')
op_table = sequence(profile(pc/'reference-host.csv'))
require([(s,o) for s,o,k in op_table] == [(s,o) for s in range(5) for o in range(358)], 'reference ops')
for i in range(5):
    counts = Counter(k for s,o,k in op_table if s==i)
    require((counts['FULLY_CONNECTED'],counts['BATCH_MATMUL']) == (50,16), 'reference op counts')
for role in ['candidate','pure','reference']:
    log = (pc/(role+'-build.log')).read_text()
    require('-DGM_SCALAR_ONLY=1' in log, role+' scalar flag')
for name in configs:
    validate((pc/(name+'.log')).read_text(),name)
    require(sequence(profile(pc/(name+'-host.csv'))) == op_table, name+' validation profile')
info = dict(source='9c7c49134a853b80d116131ead5d10c6efea70f6',baseline=BASE,
            system=platform.system(),release=platform.release(),machine=platform.machine(),
            compiler=(pc/'candidate-build.log').read_text().splitlines()[0],
            model=digest(MODEL),reference=digest(trace),start=utc(),configs=configs,warmup=1,rounds=rounds,
            cases=5,operators_per_case=358,gemm_operators_per_case=66,
            explicit_mock_simd=False,compiler_autovectorization='default -O3',
            order='Williams 4 treatments, fresh process per config, iteration 0 excluded',
            process_ns='subprocess.run incl. launch, model+trace I/O, profile writes, validation, exit',
            ops_ns='sum of operator bodies only',gemm_ns='sum of FC + BMM bodies only')
rows = []
with tempfile.TemporaryDirectory(dir=root) as tmp:
    exes = checked_binaries(pc,Path(tmp),info)
    dest.mkdir()
    (dest/'setup.json').write_text(json.dumps(info, indent=2)+'\n')
    for i in range(rounds+1):
        for position,name in enumerate(order_for(configs,i,True)):
            rows.append(run(i, position, name, exes['pure' if name=='pure' else 'candidate']))
        save(dest/'rounds.csv', rows)
summary = []
for name in configs:
    stats = dict(config=name)
    for key in ['fc_ns','bmm_ns','gemm_ns','ops_ns','process_ns']:
        def samples(c):
            return [r[key] for r in rows if r['config']==c and r['iteration']>0]
        a, b = samples(name), samples('pure')
        column = key[:-3]
        stats[column+'_median_ms'] = statistics.median(a)/1e6
        stats[column+'_min_ms'] = min(a)/1e6
        stats[column+'_max_ms'] = max(a)/1e6
        stats[column+'_pure_over_config'] = statistics.median(b)/statistics.median(a)
        stats[column+'_config_over_pure'] = statistics.median(a)/statistics.median(b)
        stats[column+'_paired_pure_over_config'] = statistics.median(y/x for x,y in zip(a,b))
    print(name, {k:v for k,v in stats.items() if 'median_ms' in k or k.endswith('_config_over_pure')})
    summary.append(stats)
save(dest/'summary.csv',summary)
print('PASS',utc(),len(rows),'runs including warmups, each checked against 5 x 358 original op outputs')
