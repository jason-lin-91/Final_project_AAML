"""Check mask and exhaustive LUT against already generated reference trace, with no timing."""
from pathlib import Path
from collections import Counter
import csv, struct
import sys
D=Path(sys.argv[1])
with (D/'mask.csv').open() as f: mask=list(csv.DictReader(f))
with (D/'lut.csv').open() as f: lut={(int(r['mul']), int(r['bmm_int8'])):int(r['mul_int8']) for r in csv.DictReader(f)}
assert len(mask)==358 and len(lut)==8*256
with Path('Platform/build/gemm-proof/reference.trace').open('rb') as f, (D/'prefix.csv').open('w') as dest:
    writer=csv.writer(dest,lineterminator='\n')
    writer.writerow(['sample','op','bytes','fnv1a32','sha256'])
    for sample in range(5):
        assert len(f.read(1000))==1000
        full=partial=ignore=live=total=0
        for i,r in enumerate(mask):
            s,o,t,ty,rank,n=struct.unpack('<6i',f.read(24))
            assert s==sample and o==i==int(r['op']) and t==int(r['tensor']) and n==int(r['total_bytes'])
            shape=struct.unpack('<'+'i'*rank,f.read(rank*4))
            data=f.read(n)
            assert len(data)==n
            k=int(r['compare_prefix_bytes'])
            if k!=n:
                import hashlib
                fnv=2166136261
                for value in data[:k]: fnv=((fnv^value)*16777619)&0xffffffff
                writer.writerow([s,o,k,f'{fnv:08x}',hashlib.sha256(data).hexdigest()])
            if k==n: full+=1
            elif k==0: ignore+=1
            else:
                assert 328<=i<=352 and shape[-2]==125 and shape[-1]==k
                partial+=1
            live+=k
            total+=n
            if 24<=i<=318 and (i-24)%42==0:
                assert n==len(prev)==125000
                table=bytes(lut[i,(x+128)%256-128]&255 for x in range(256))
                assert prev.translate(table)==data
                print(f'sample={sample} op={i} actual_bmm_signed_range=[{min(memoryview(prev).cast("b"))},{max(memoryview(prev).cast("b"))}] mul_counts={dict(Counter(data))}')
            if i==353: assert data==prev[:512]
            prev=data
        print(f'PASS sample={sample} full={full} ignored={ignore} partial={partial} checked={live} bytes total={total}')
    assert not f.read(1)
