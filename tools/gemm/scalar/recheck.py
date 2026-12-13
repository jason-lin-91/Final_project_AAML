#!/usr/bin/env python3
"""Recompute counters and medians from a collected archive. No compiled code required."""
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import re
import statistics
import sys
import tarfile

TIMED = ['pure', 'off', 'int8', 'tile']
SCALAR = TIMED + 'handoff fast64 fastall wide mix portable all chain lanes resident stream'.split()
NEON = 'wide fast64 mix portable all'.split()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def unpack(path):
    with tarfile.open(path,'r:gz') as tar:
        return {m.name: tar.extractfile(m).read().decode() for m in tar}


def table(text):
    return list(csv.DictReader(StringIO(text)))


def verify(log, profile, name, cases, neon):
    tag = f'{name} n={cases} neon={neon}'
    require(re.findall('^config=(\\w+) cases=(\\d+) ',log,re.M) == [(name,str(cases))], tag+' banner')
    require(re.findall(r'^\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.$',log,re.M) ==
            list('01234') and 'Total PASS: 5\nTotal FAIL: 0\n' in log, tag+' public checker')
    require(re.findall(r'^TRACE_OK sample=(\d+) ops=358$',log,re.M) ==
            list(map(str,range(cases))), tag+' trace')
    lines = [line for line in log.splitlines() if line.startswith('GEMM ')]
    require(len(lines) == (0 if name in ('reference','pure') else cases), tag+' dispatch')
    for i,line in enumerate(lines):
        parts = line.split()[1:]
        values = {k:int(v) for k,v in (field.split('=') for field in parts)}
        require(len(values) == len(parts) and values.pop('sample') == i, tag+' sample')
        if name == 'off':
            require(not any(values.values()),tag+' unexpected mock')
            continue
        require(values['fc'] == 50 and values['bmm'] == 16 and values['commands'] > 0 and
                values['macs'] + values['avoided_macs'] == 3273991168, tag+' dense equivalent')
        panel = neon and name in ('fast64','wide','mix')
        require(values.get('panel',0) == int(panel),tag+' panel')
        if name in ('wide','lanes','mix','resident','stream','portable','chain'):
            resident = dict(wide=896,lanes=512,mix=320,resident=512,stream=512,portable=320,chain=0)
            require(values['resident_jobs'] == resident[name],tag+' resident')
            require(values['lane_jobs'] == (896 if panel and name == 'wide' else 0),tag+' lanes')
        if name in ('int8','tile'):
            require(values['commands'] == 6161 and values['avoided_macs'] == 0 and
                    (values['post_bytes'] > 0) == (name == 'tile'),tag+' plain mock')
    ops = table(profile)
    require([(int(r['sample']),int(r['op'])) for r in ops] ==
            [(s,i) for s in range(cases) for i in range(358)],tag+' profile')
    totals = Counter()
    for i in range(cases):
        sample = ops[358*i:358*i+358]
        counts = Counter(row['kind'] for row in sample)
        require((counts['FULLY_CONNECTED'],counts['BATCH_MATMUL']) == (50,16),tag+' operators')
        for r in sample:
            totals[r['kind']] += int(r['host_ns'])
    fc,bmm = totals['FULLY_CONNECTED'],totals['BATCH_MATMUL']
    return dict(fc_ns=fc,bmm_ns=bmm,gemm_ns=fc+bmm,ops_ns=sum(totals.values()))


def check(root):
    info = json.loads((root/'setup.json').read_text())
    require(info['source'] == '9c7c49134a853b80d116131ead5d10c6efea70f6', 'source')
    require(info['configs'] == TIMED and info['warmup'] == 1 and info['rounds'] == 4, 'design')
    groups = [('check', TIMED)]
    if info['system'] == 'Linux':
        groups += [('scalar25',SCALAR), ('neon25',NEON)]
    ref = ''
    for group,names in groups:
        data = unpack(root/(group+'.tar.gz'))
        cases = 5 if group == 'check' else 25
        neon = group == 'neon25'
        require(data['summary.csv'] == (root/(group+'.csv')).read_text(),group+' index')
        require([(r['config'],r['exit'],r['result']) for r in table(data['summary.csv'])] ==
                [(name,'0','PASS') for name in ['reference']+names],group+' status')
        require(data['reference.csv'].startswith(ref),group+' manifest disagreement')
        ref = data['reference.csv']
        require(len(table(ref)) == cases*360,group+' manifest length')
        flag = '-march=armv8.2-a+dotprod' if neon else '-DGM_SCALAR_ONLY=1'
        for role in ['candidate','reference']+(['pure'] if 'pure' in names else []):
            build = data[role+'-build.log']
            require(flag in build,group+' '+role+' compiler flag')
            if role in ('candidate','pure') and group == 'check':
                require(build.splitlines()[-2:] == ['binary_sha256='+info[role],info[role+'_build']],
                        role+' binary binding')
        for name in ['reference']+names:
            verify(data[name+'.log'],data[name+'-host.csv'],name,cases,neon)
        print('PASS',group,len(names),'configs x',cases,'cases x 358 ops, checker and dispatch')
    raw = unpack(root/'raw.tar.gz')
    rows = table((root/'rounds.csv').read_text())
    require(len(rows) == 20 and len(raw) == 40,'incomplete timing set')
    orders = [TIMED] + [[TIMED[(i+k)%4] for k in (0,1,3,2)] for i in range(4)]
    for idx,r in enumerate(rows):
        i,pos = divmod(idx,4)
        name = orders[i][pos]
        require((int(r['iteration']),int(r['position']),r['config'],r['exit']) ==
                (i,pos,name,'0'),'order or exit')
        stem = f'{i}-{name}'
        results = verify(raw[stem+'.log'],raw[stem+'-host.csv'],name,5,False)
        require(all(int(r[k]) == v for k,v in results.items()),stem+' times')
    print('PASS 20 fresh processes x 1790 operator records, including one warm-up per config')
    summary = table((root/'summary.csv').read_text())
    require([r['config'] for r in summary] == TIMED,'summary order')
    for row in summary:
        name = row['config']
        for key in ('fc','bmm','gemm','ops','process'):
            def series(c):
                return [int(r[key+'_ns']) for r in rows[4:] if r['config'] == c]
            values,pure = series(name),series('pure')
            m,p = statistics.median(values),statistics.median(pure)
            expected = dict(median_ms=m/1e6,min_ms=min(values)/1e6,max_ms=max(values)/1e6,
                            pure_over_config=p/m,config_over_pure=m/p,
                            paired_pure_over_config=statistics.median(y/x for x,y in zip(values,pure)))
            require(all(float(row[key+'_'+k]) == v for k,v in expected.items()),name+' '+key)
        print(name, 'FC+BMM ms', row['gemm_median_ms'], 'all op ms',row['ops_median_ms'],
              'process ms',row['process_median_ms'],'pure/config GEMM',row['gemm_pure_over_config'])
    log = (root/'l3.log').read_text()
    require(re.findall(r'^xorshift32=0x62a41b7d panel=(\d) rounds=300000 ',log,re.M) == ['0','1'] and
            re.findall(r'^PASS jobs=300000 values=1920000 .*fnv1a32=(\w+)$',log,re.M) ==
            ['8ce043b0']*2, 'L3 differential')
    print('PASS scalar and NEON L3 logs, 300000 jobs / 1920000 values each')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
