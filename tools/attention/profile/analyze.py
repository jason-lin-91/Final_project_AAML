"""Decode one 65 MHz profile. No external packages, no measurements estimated from MACs."""
import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

HZ = 65_000_000
BASE = 'baf9cfa80920ec34c610337037b3634b0b1eaeaa'
BASE_LOG = '7788ec0bd9067149dabac5c1e3b2c6e89db9b0f99b08c146094ec49382f650ce'
BIT = 'baecebfcbc2cbf3e60aacf14d97899f04f18baf5566c38537b2272f1aa8ef763'
MODEL = '8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a'
PARTS = ('norm_residual_mean','norm_variance_inv','norm_gain_center','norm_affine',
         'v_reduction','v_pack','bmm_repack')
COMMAND = ('setup','start','wait')
def check(ok, info):
    if not ok:
        raise ValueError(info)

def read(log):
    return log.read_bytes().decode(errors='replace').replace('\r','')

def sizes(op):
    if 17 <= op < 353:
        return (op-17)//42+1, (op-17)%42+17
    return 0, op

def group(op):
    layer,k = sizes(op)
    if not layer:
        if k<=4: return 'mask'
        if k<=6: return 'embedding'
        if k<=16: return 'embedding_norm'
        return 'classifier'
    if k in (35,48) and layer<8: return 'norm_misc'
    if k in (45,58) and layer<8: return 'norm_copy'
    if 35<=k<=45 or 48<=k<=58: return 'tail_norm' if layer==8 else 'bypass'
    if k in (46,47): return 'ffn_wrapper'
    if k in (28,34): return 'projection_wrapper'
    if layer not in (2,5): return 'bypass'
    if k in (17,20): return 'projection_wrapper'
    if k in (18,21): return 'qk_reshape'
    if k in (19,22): return 'qk_transpose'
    if k==23: return 'score_wrapper'
    if k==24: return 'score_lut'
    if k==33: return 'head_merge'
    return 'bypass'

def expected(op):
    layer,k = sizes(op)
    if not layer:
        if k in (354,356): return [('classifier',1,512 if k==354 else 2,512,5)]
        return []
    dynamic = layer in (2,5)
    if k in (17,20) and dynamic: return [('QK',125,512,512,5)]
    if k==23 and dynamic: return [('scores',125,125,64,7)]*8
    if k==28: return [('V',125,512,512,5)] + ([('context',None,64,125,7)]*8 if dynamic else [])
    if k==34: return [('projection',125 if dynamic else 1,512,512,5)]
    if k==46: return [('expand',1 if layer==8 else 125,2048,512,5)]
    if k==47: return [('shrink',m,512,2048,5) for m in ([1] if layer==8 else [32,32,32,29])]
    return []

def output_rows(run):
    check(re.findall(r'Running Test Case (\d+)',run)==list('01234'),'test order')
    check(re.findall(r'^\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.$',run,re.M)==list('01234'),'goldens')
    check('Invoke failed' not in run and '[FAIL]' not in run and
          run.count('Total PASS: 5\nTotal FAIL: 0')==1,'checker')
    lines=[s for s in run.splitlines() if 'Output[' in s]
    check(len(lines)==10 and all(s.endswith(' [PASS]') for s in lines),'output count or flag')
    if any('\0' in s for s in lines):
        # The recorded profile has corrupted printf("%.6f") fields only.
        # Accept its exact ten lines for status/timing alone. Never repair,
        # substitute host values or report a numeric comparison for this log.
        check(hashlib.sha256('\n'.join(lines).encode()).hexdigest()==
              'd7d61afd6a2ab16f8a9e83e20f1b22fcc842dae7d8fab28b738de4e0b6beb601',
              'unknown output corruption')
        check(all('Output[%d]: Actual='%(i%2) in s and ', Golden=' in s
                  for i,s in enumerate(lines)),'unreadable PASS flag')
        return None
    out=re.findall(r'^Output\[(\d+)\]: Actual=(-?\d+\.\d{6}), Golden=(-?\d+\.\d{6}) \[PASS\]$',run,re.M)
    check([s[0] for s in out]==list('01'*5),'10 outputs')
    return out

def totals(text):
    check(text.count('main> t')==1 and text.count('STAGE complete')==1, 'menu or exit')
    run=text.split('main> t')[1].split('main>')[0]
    values = output_rows(run)
    rows=re.findall(r'^Cycles: (\d+)\nTime \((\d+) Hz\): (\d+) ms$',run,re.M)
    check(len(rows)==6 and run.count('Total for 5 samples:\nCycles: '+rows[-1][0]+'\n')==1,'total')
    for n,hz,ms in rows:
        check(int(hz)==HZ and int(n)*1000//HZ==int(ms),'timing')
    cycles=[int(r[0]) for r in rows]
    check(sum(cycles[:5])==cycles[-1] and all(0<n<2**32 for n in cycles[:5]),'sum or wrap')
    return cycles, values

def decode(text):
    check(text.count('PROFILE_BEGIN')==text.count('PROFILE_END')==1, 'duplicate or missing profile')
    marker='PROFILE_BEGIN nodes=1790 jobs=455 errors=0\n'
    check(marker in text and text.index('Total FAIL: 0')<text.index(marker), 'profile header or placement')
    lines=text.split(marker)[1].split('PROFILE_END')[0].splitlines()
    check(len(lines)==1790+455,'profile length')
    ops,jobs=[],defaultdict(list)
    last=-1
    for i,line in enumerate(lines):
        isop=i<1790
        fields=line.split()
        check(len(fields)==(10 if isop else 11) and fields[0]==('OP' if isop else 'JOB')
              and all(s.isdecimal() and int(s)<2**32 for s in fields[1:]),('record',i,line))
        ix,*vals=map(int,fields[1:])
        if isop:
            check(ix==i and vals[0]>0,('op',i))
            ops.append(vals)
        else:
            check(last<=ix<1790 and vals[-1]==0 and min(vals[4:8])>0,('job',i))
            jobs[ix].append(vals)
            last=ix
    op_table,cmd_table,buckets=[],[],[Counter() for i in range(5)]
    for ix,(total,*parts) in enumerate(ops):
        sample,op=divmod(ix,358)
        layer,k=sizes(op)
        label=group(op)
        where=[layer in range(1,8) and k in (35,48)]*4+[
            layer not in (2,5) and k==28, layer in (2,5) and k==28, layer in (2,5) and k==23]
        check([v>0 for v in parts]==where,('incorrect phase',ix,parts))
        bucket=buckets[sample]
        bucket.update(dict(zip(PARTS,parts)))
        plan=expected(op)
        check(len(plan)==len(jobs[ix]),('job count',sample,op,len(jobs[ix]),len(plan)))
        command_time=0
        for j,((role,em,en,ek,ec),(m,n,depth,ctrl,setup,start,wait,busy,status)) in enumerate(zip(plan,jobs[ix])):
            check((m==em if em else m in (1,125)) and (n,depth,ctrl)==(en,ek,ec), ('dimensions',sample,op,j))
            bucket.update(setup=setup,start=start,wait=wait)
            command_time+=setup+start+wait
            cmd_table.append([sample,op,layer,role,j,m,n,depth,ctrl,setup,start,wait,busy,status])
        other=total-sum(parts)-command_time
        check(other>=0,('negative residual',ix,total,parts,command_time))
        bucket[label]+=other
        op_table.append([sample,op,layer,k,label,total,*parts,command_time,other])
    return op_table,cmd_table,buckets

def csvwrite(d,name,header,rows):
    with (d/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)

def report(folder):
    path = folder/'board.log'
    text=read(path)
    old=folder/'baseline.log'
    check(hashlib.sha256(old.read_bytes()).hexdigest()==BASE_LOG,'baseline')
    check((folder/'sent').read_bytes()==b't\n' and (folder/'exit.code').read_text().strip()=='0','markers')
    check((folder/'started').read_text().strip()==BASE and
          (folder/'build.exit').read_text().strip()=='0','build markers')
    check(hashlib.sha256((folder/'overlay.sha256').read_bytes()).hexdigest()+
          '  ../overlay.sha256' in text, 'overlay fingerprint')
    fw=(folder/'firmware.txt').read_text()
    check(fw in text and re.fullmatch(r'app SHA256 [0-9a-f]{64}\nembedded model SHA256 '+MODEL+r'\n',fw),
          'loaded firmware')
    check('Diagnostic overlay on '+BASE in text and BIT+'  build/out.bit' in text and
          'embedded model SHA256 '+MODEL in text,'source, bitstream or model')
    check('STAGE profile verified' in text and 'make prog' in text and 'make run' in text,'setup')
    check('PROJECT_CONFIG=project.mk' in text and 'USE_SOFTWARE_CFU=0' in text,'config')
    check(text.index('PROFILE_END')<text.index('Total for 5 samples:'),'profile not in summary')
    for s in ('FIXED','LUT','TAIL','LAYOUT','NORM'):
        check('-DATTENTION_'+s+'=1' in text,s)
    orig,outputs=totals(read(old))
    cycles,values=totals(text)
    check(outputs is not None,'baseline outputs')
    if values is not None:
        check(outputs==values,'output change at printed precision')
    ops,jobs,buckets=decode(text)
    host=read(folder/'host.log')
    check(output_rows(host)==outputs,'host vs clean baseline at printed precision')
    host_jobs=decode(host)[1]
    check([r[:9] for r in jobs]==[r[:9] for r in host_jobs],'host vs board shapes')
    for i,b in enumerate(buckets):
        rem=cycles[i]-sum(b.values())
        check(rem>=0,('sum',i))
        b['outside_ops']=rem
    whole=sum(buckets,Counter())
    check(sum(whole.values())==cycles[-1],'accounting')
    byjob=defaultdict(Counter)
    for s,op,layer,name,index,m,n,k,ctrl,setup,start,wait,busy,status in jobs:
        # v1 G_COMP runs for K+14 clocks on each 8x8 (including edge) tile.
        # G_DRAIN visits valid output bytes only. These counts are derived,
        # not measured by additional hardware counters.
        comp=((m+7)//8)*((n+7)//8)*(k+14)
        drain=m*n
        check(comp+drain<=busy<=setup+start+wait,('inconsistent busy',s,op,index))
        byjob[name].update(jobs=1,setup=setup,start=start,wait=wait,busy=busy,
                           wall=setup+start+wait,derived_comp=comp,derived_drain=drain)
    cmd=sum(byjob.values(),Counter())
    print('Source',BASE,'board.log SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
    print('5/5 per official checker, 10 PASS flags, 1790 ops, 455 commands, status OK')
    if values is None:
        print('WARNING profile Actual/Golden decimals contain NULs. No numeric comparison to profile.')
    else:
        print('Profile matches clean baseline at printed precision')
    print('Mac matches 455 profile command shapes and 10 clean baseline outputs at printed precision')
    print('case,base_cycles,profile_cycles,profile_s,delta_pct')
    for i,(a,b) in enumerate(zip(orig,cycles)):
        print('%s,%d,%d,%.6f,%+.4f'%('all' if i==5 else i,a,b,b/HZ,(b/a-1)*100))
    def row(label,value):
        print('%-23s %11d %9.5fs %7.3f%%'%(label,value,value/HZ,100*value/cycles[-1]))
    print('Nonoverlap totals')
    for key,value in whole.most_common():
        row(key,value)
    print('Rollups within these totals')
    row('NPU setup+start+wait',cmd['wall'])
    row('busy overlaps wait',cmd['busy'])
    row('norm incl. copy',sum(v for k,v in whole.items() if k.startswith('norm_')))
    row('FFN command windows',byjob['expand']['wall']+byjob['shrink']['wall'])
    row('embedding ops 5-16',whole['embedding']+whole['embedding_norm'])
    row('attention movement',sum(whole[k] for k in
        ('qk_transpose','qk_reshape','v_pack','head_merge','bmm_repack')))
    row('CPU outside commands',cycles[-1]-cmd['wall'])
    row('FFN2 full-row windows',sum(sum(j[9:12]) for j in jobs if j[3]=='shrink' and j[2]<8))
    print('Derived from v1 state lengths and recorded shapes, inside busy')
    row('G_COMP derived',cmd['derived_comp'])
    row('G_DRAIN derived',cmd['derived_drain'])
    row('other busy derived',cmd['busy']-cmd['derived_comp']-cmd['derived_drain'])
    print('Role,commands,setup_s,start_s,wait_s,busy_s,wall_s')
    for k,v in sorted(byjob.items(),key=lambda pair:-pair[1]['wall']):
        print(','.join([k,str(v['jobs'])]+[f'{v[t]/HZ:.6f}' for t in ('setup','start','wait','busy','wall')]))
    print('WAIT minus busy range per command',min(j[11]-j[12] for j in jobs),max(j[11]-j[12] for j in jobs))
    print('Context rows',dict(Counter(x[5] for x in jobs if x[3]=='context')))
    csvwrite(folder,'ops','sample op layer local label inclusive '+' '.join(PARTS)+' setup_start_wait remaining',ops)
    csvwrite(folder,'jobs','sample op layer role index M N K ctrl setup start wait busy status',jobs)
    csvwrite(folder,'breakdown','category test0 test1 test2 test3 test4 total seconds percent',
             ([k]+[b[k] for b in buckets]+[v,v/HZ,100*v/cycles[-1]] for k,v in whole.most_common()))
    fields='jobs setup start wait busy wall derived_comp derived_drain'
    csvwrite(folder,'roles','role '+fields,
             ([k]+[v[f] for f in fields.split()] for k,v in byjob.items()))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    report(parser.parse_args().directory)
