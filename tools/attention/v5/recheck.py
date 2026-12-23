"""Recalculate public work from command streams, QK masks and reference records."""
import csv, hashlib, io, json, re, subprocess, tarfile
from pathlib import Path
base=Path(__file__).resolve().parents[1]/'evidence/v5'
if not __debug__:
    raise ValueError('Assertions must be enabled')
def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode())))
def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check_digest_list(d,p):
    for r in p.read_text().splitlines():
        h,f=r.split('  ',1)
        assert hash_file(d/f)==h,f
check_digest_list(base/'board',base/'board/files.sha256')
# This is an archive replay, not a validation of later source revisions.
revision = 'da7d5e27ef7911775d00005934ba75343070f895'
for line in (base/'sources.sha256').read_text().splitlines():
    digest,name=line.split('  ',1)
    data=subprocess.check_output(['git','show',revision+':'+name],cwd=base.parents[3])
    assert hashlib.sha256(data).hexdigest()==digest,name
print('Verified archived V5 sources at',revision)
if (base/'files.sha256').exists():
    check_digest_list(base,base/'files.sha256')
with tarfile.open(base/'board/review.tar.gz') as t:
    ops=rows(t.extractfile('evidence/profile/ops.csv').read())
    jobs=rows(t.extractfile('evidence/profile/jobs.csv').read())
assert len(ops)==1790 and len(jobs)==350
control=[tuple(int(j[k]) for k in ('M','N','K')) for j in jobs]
expected=rows((base/'bounds.csv').read_bytes())
assert len(expected)==50
stats=json.loads((base/'summary.json').read_text())
def commands(text):
    return [tuple(map(int,t)) for t in re.findall(r'^GEMM_CMD (\d+) (\d+) (\d+)$',text,re.M)]
def mac(ops):
    return sum(m*n*k for m,n,k in ops)
with tarfile.open(base/'checks.tar.gz') as t:
    def get(name):
        return t.extractfile('software/'+name+'.log').read().decode()
    gold=None
    for label in ('cache','sum','matrix','both'):
        trial=label in ('matrix','both')
        dispatch=[]
        for job,dims in zip(jobs,control):
            if trial and job['role']=='scores':
                i = 2*int(job['sample']) + (int(job['layer'])==5)
                size=int(expected[i]['head'+job['index']])
                if size:dispatch.append((size,125,64))
            else:dispatch.append(dims)
        for run in get(label+'-runner').split('ROUND ')[1:]:
            assert commands(run)==dispatch
            out=re.findall(r'^Output\[[01]\]: .*\[PASS\]$',run,re.M)
            assert len(out)==10 and run.count('ALL OUTPUTS PASS.')==5
            if gold is None:gold=out
            assert out==gold
        isa=get(label+'-isa')
        masks=re.findall(r'^QK_ROWS ([01]{1000})$',isa,re.M)
        assert len(masks)==(50 if trial else 0)
        for r,bits in zip(expected,masks):
            assert int(r['omitted'])==bits.count('0')
            for h in range(8):
                assert int(r['head'+str(h)])==bits[125*h:125*(h+1)].count('1')
        data=stats[label]
        assert (data['five_jobs'], data['five_mac'])==(len(dispatch),mac(dispatch))
        assert (data['all_jobs'], data['all_mac'])==(len(commands(isa)),mac(commands(isa)))
        assert isa.count(' ops=358 ')==25
        if label!='cache':
            for name,n in [('poison-51',25),('poison-204',25),('san',5),('drift',5)]:
                b=get(label+'-'+name)
                assert b.count(' ops=358 ')==n and 'runtime error:' not in b
                assert re.findall(r'^QK_ROWS ([01]{1000})$',b,re.M)==([] if name=='drift' else masks[:2*n])
        print(label, '5 public jobs',len(dispatch),'logical MAC',mac(dispatch),'25 samples PASS')
skipped=sum(int(r['omitted']) for r in expected[:10])
delta=mac(control)-mac(dispatch)
assert delta==skipped*125*64
print('Five public omitted',skipped,'of 10000 score rows, saved',delta,'MAC, %.4f%% total'%(100*delta/mac(control)))
print('25 samples omitted',sum(int(r['omitted']) for r in expected),'of 50000 rows')
for layer in (2,5):
    items=[r for r in expected[:10] if int(r['layer'])==layer]
    score=[r for r in ops if int(r['layer'])==layer and int(r['local'])==23]
    lut=[r for r in ops if int(r['layer'])==layer and int(r['local'])==24]
    assert len(score)==len(lut)==5
    old=sum(int(r['inclusive']) for r in score+lut)
    # Score calculation, copies and LUT are one unit in the candidate.
    # Cost must include all scans, compaction, NPU commands and LUT lookups.
    print('Layer',layer,'omitted',sum(int(r['omitted']) for r in items),
          'of 5000. Prior profile score + LUT budget',old,'cycles (%.6fs)'%(old/65e6))
print('This replay counts work only. See v5/SW_PAIR.md for separate board results.')
