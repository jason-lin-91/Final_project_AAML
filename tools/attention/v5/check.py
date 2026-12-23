"""Offline paired tests of the two proposed software kernels.

Run tools/attention/combined.py first to build the 151 pinned host objects.
Only the test process sees the reference trace. No target connection.
"""
from pathlib import Path
import argparse, csv, json, re, struct, sys, tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import combined as c

v, m = c.v, c.mac
here = Path(__file__).resolve().parent
check = v.check
base_cfg = m.VARIANTS['cfu'] + ('EMBED',)
# Independent pinned-model reference from original BMM + MUL, where the
# zero-dot class maps to a single byte. These values are not kernel inputs.
bounds = {2: (22, 11, 29686), 5: (-11, -4, 88521)}

def oracle(trace):
    expected, hits = [], []
    with trace.open('rb') as f:
        for s in range(25):
            f.read(1000)
            vals = []
            for op in range(358):
                sample, i, tensor, typ, rank, n = struct.unpack('<6i', f.read(24))
                check((sample, i, tensor) == (s, op, 150+op), 'trace metadata')
                f.read(rank*4)
                vals.append(f.read(n))
            check(vals[4] == bytes([127])*125, 'mask')
            count = 0
            for start in [6]+[42*l+k for l in range(7) for k in (35,48)]:
                keys = list(zip(vals[start+1],vals[start+5]))
                check(len(keys) == 125, 'normalization rows')
                count += len(keys) - len(set(keys))
            hits.append(count)
            for l,(zq,zk,threshold) in bounds.items():
                i = 23 + (l-1)*42
                def norms(data, zp):
                    return [sum((x-zp)**2 for x in r) for r in struct.iter_unpack('64b',data)]
                q,k = norms(vals[i-1],zq), norms(vals[i-4],zk)
                rows,mask = [],[]
                for h in range(8):
                    hi = max(k[h*125:(h+1)*125])
                    active = 0
                    for r in range(h*125,(h+1)*125):
                        mask.append('1' if q[r]*hi > threshold**2 else '0')
                        if q[r]*hi > threshold**2:
                            active += 1
                            continue
                        # Held-out check. Decisions only use Q/K.
                        a = slice(r*125,(r+1)*125)
                        check(len(set(vals[i+1][a])) == 1, 'nonuniform multiply')
                        check(vals[i+4][a] == bytes([130])*125, 'nonuniform softmax')
                    rows.append(active)
                expected.append((s,l,threshold,rows,1000-sum(rows),''.join(mask)))
        check(not f.read(1),'trace tail')
    return expected,hits

def commands(body):
    return [tuple(map(int,job)) for job in re.findall(r'^GEMM_CMD (\d+) (\d+) (\d+)$',body,re.M)]

def plan(baseline, rows):
    plans = []
    for s in range(25):
        heads = iter(rows[2*s][3]+rows[2*s+1][3])
        n = 0
        for job in baseline[70*s:70*s+70]:
            if job == (125,125,64):
                n += 1
                active = next(heads)
                if active:
                    plans.append((active,125,64))
            else:
                plans.append(job)
        check(n == 16,'original score commands')
    return plans

def validate(body, opts, count, poison, expected, hits, scores, drift=False):
    check(m.outputs(body,1) == scores, 'public values')
    check('runtime error:' not in body and 'ERROR:' not in body,'sanitizer')
    qk = 'QK' in opts and not drift
    obs = [(int(s),int(l),int(t),list(map(int,r.split(','))),int(o))
           for s,l,t,r,o in re.findall(
               r'^QK sample=(\d+) layer=(\d+) radius=(\d+) rows=([0-9,]+) omitted=(\d+)$',body,re.M)]
    reference = expected[:2*count] if qk else []
    check(obs == [entry[:5] for entry in reference],'bounded rows')
    check(re.findall(r'^QK_ROWS ([01]{1000})$',body,re.M) ==
          [entry[5] for entry in reference], 'row identities')
    for i in range(count):
        dropped = sum(e[4] for e in obs[2*i:2*i+2])
        live = 21907421 if drift else 11086301-125*dropped
        removed,partial = (0,0) if drift else (104,36)
        check(body.count(f'TRACE_OK sample={i} ops=358 ignored={removed} partial={partial} '
                         f'live={live} total=21907421 poison={poison}\n')==1,'trace coverage')
        packed = (not drift and 'PACK_SUM' in opts)
        h = 0 if drift else sum(hits[:i+1])
        aligned = (i+1)*1875 if packed else 0
        check(body.count(f'REUSE sample={i} hits={h} aligned={aligned}\n')==1,'reuse or alignment')
        check(body.count(f'NORM_PATH sample={i} table=0 cfu={0 if drift else 15*(i+1)}\n')==1,'CFU')
    internal = [(int(s),int(h)) for s,h in re.findall(
        r'^INTERNAL sample=(\d+) bytes=6017500 shared_heads=(\d+)$',body,re.M)]
    check([s for s,h in internal] == ([] if drift else list(range(count))),'intermediates')
    check(body.count('TRACE_OK ')==count,'extra trace')
    return internal

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--trace',type=Path,help='Optional already recorded, pinned trace')
    args=ap.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True)
    v.check_inputs()
    check(len(m.COMMON)==151,'run combined.py first')
    c.check_patches(m.COMMON)
    inputs=sorted(m.PROJECT.glob('attention*')) + sorted(here.rglob('*.cc')) + [
        here/'guard.sh',v.SW/'app/npu_isa.h',v.HERE/'v4/mac_verify.py',
        here/'check.py',v.HERE/'audit.cc',v.HERE/'combined.py',v.SW/'project.mk',v.HERE/'profile/host.cc']
    def fingerprints():
        return ''.join(f'{v.digest(p)}  {p.relative_to(v.ROOT)}\n' for p in inputs)
    before = fingerprints()
    (out/'sources.sha256').write_text(before)
    def run(name,*args):
        with (out/(name+'.log')).open('w') as f:
            return v.run(args,f)
    with tempfile.TemporaryDirectory(dir=v.BUILD) as wd, (out/'build.log').open('w') as build:
        tmp=Path(wd)
        m.audit_overlay(tmp/'audit_v4.cc')
        v.run(['c++','-O3','-std=c++11','-I'+str(m.PROJECT),'-fsanitize=address,undefined',
               '-fno-sanitize-recover=all',here/'math_test.cc','-o',tmp/'math'],build)
        print(run('math',tmp/'math').splitlines()[-1],flush=True)
        print(run('guard','bash',here/'guard.sh').splitlines()[-1],flush=True)
        trace = args.trace.resolve() if args.trace else tmp/'peer.trace'
        if not args.trace:
            m.build(tmp/'peer',m.PROJECT,(),True,build)
            c.exp.verify_trace(run('peer',tmp/'peer',v.MODEL,trace,'record',25,-1),())
        check(v.digest(trace)==c.exp.TRACE_HASH,'reference hash')
        expected,hits=oracle(trace)
        with (out/'bounds.csv').open('w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['sample','layer','threshold',*['head'+str(i) for i in range(8)],'omitted'])
            for s,l,t,rows,n,mask in expected:w.writerow([s,l,t,*rows,n])
        results={}
        for label,extra in [('cache',()),('sum',('PACK_SUM',)),('matrix',('QK',)),('both',('PACK_SUM','QK'))]:
            opts=base_cfg+extra
            c.isa_build(tmp,tmp/'runner',opts,False,build)
            body=run(label+'-runner',tmp/'runner',v.MODEL)
            values=m.outputs(body,2)
            rounds=body.split('ROUND ')[1:]
            check(len(rounds)==2 and commands(rounds[0])==commands(rounds[1]),'repeated runner')
            if label=='cache':scores=values[:10]
            check(values==scores*2,'runner values')
            c.isa_build(tmp,tmp/'isa',opts,True,build)
            stream=run(label+'-isa',tmp/'isa',v.MODEL,trace,'compare',25,-1)
            internals=validate(stream,opts,25,-1,expected,hits,scores)
            if label=='cache':
                baseline=commands(stream)
                check(len(baseline)==1750,'25 baseline runs')
                shared=internals
            check(internals==shared,'shared head change')
            dispatch=plan(baseline,expected) if 'QK' in extra else baseline
            check(commands(stream)==dispatch,'25 matrix plans')
            public=commands(rounds[0])
            check(public==dispatch[:len(public)] and
                  len(public)==350-(sum(r==0 for s,l,t,rows,n,mask in expected[:10] for r in rows)
                                     if 'QK' in extra else 0),'5 public plans')
            def work(ops):return sum(a*b*k for a,b,k in ops)
            results[label]=dict(five_jobs=len(public),five_mac=work(public),
                                all_jobs=len(dispatch),all_mac=work(dispatch),
                                public_hits=sum(hits[:5]),public_aligned=9375 if 'PACK_SUM' in opts else 0)
            print(label,'runner 2 x 5, 25 x 358 PASS',results[label],flush=True)
            if label!='cache':
                m.build(tmp/'audit',m.PROJECT,opts,True,build)
                for byte in [51,204]:
                    raw=run(f'{label}-poison-{byte}',tmp/'audit',v.MODEL,trace,'compare',25,byte)
                    check(validate(raw,opts,25,byte,expected,hits,scores)==shared,'poison')
                raw=run(label+'-drift',tmp/'audit',v.MODEL,trace,'drift',5,-1)
                validate(raw,opts,5,-1,expected,hits,scores,drift=True)
                m.build(tmp/'san',m.PROJECT,opts,True,build,sanitize=True)
                raw=run(label+'-san',tmp/'san',v.MODEL,trace,'compare',5,51)
                check(validate(raw,opts,5,51,expected,hits,scores)==shared[:5],'sanitizer')
                print(label,'2 x 25 poison, 5 drift and 5 ASan/UBSan PASS',flush=True)
        check(v.digest(trace)==c.exp.TRACE_HASH and before==fingerprints(),'source drift')
    v.check_inputs()
    (out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__ == '__main__':
    main()
