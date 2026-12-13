#!/usr/bin/env python3
"""Change one byte of a private trace at a time. Never write the original."""
from pathlib import Path
import argparse
import struct
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from pc_suite import CACHE, MODEL, digest, official_ok


def main(pc):
    folder = CACHE/'traces'/(pc/'trace_id.txt').read_text().strip()
    exe = CACHE/'release/candidate/suite'
    if (pc/'candidate-build.log').read_text().splitlines()[-2] != 'binary_sha256='+digest(exe):
        raise RuntimeError('wrong candidate')
    with (folder/'outputs.bin').open('rb') as f:
        f.seek(1000)
        offsets = []
        for op in range(358):
            s,i,_,_,rank,n = struct.unpack('<6i',f.read(24))
            if s or i!=op or rank<0 or n<=0:
                raise RuntimeError('invalid trace')
            f.seek(4*rank,1)
            offsets.append(f.tell())
            f.seek(n,1)
        end = f.tell()
        f.seek(0)
        data = bytearray(f.read(end))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'copy.bin'
        for mode, op, byte, accepted in [
            ('dead',17,0,True), ('dead',24,0,False), ('dead',66,0,False),
            ('dead',328,511,False), ('dead',328,512,True),
            ('dead',330,0,False), ('dead',340,2047,False),
            ('dead',353,0,False), ('poison',341,0,False),
            ('exact',18,0,False), ('qk',328,512,False), ('cls',17,0,False)]:
            k = offsets[op]+byte
            data[k] ^= 1
            path.write_bytes(data)
            data[k] ^= 1
            result = subprocess.run([exe,MODEL,path,Path(tmp)/'profile.csv','handoff_'+mode,'1'],
                                    text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            first = [s for s in result.stdout.splitlines() if s.startswith('FIRST_DIFF')]
            ok = (result.returncode == 0 and official_ok(result.stdout,1)) if accepted else (
                result.returncode == 3 and len(first)==1 and f' op={op} ' in first[0]
                and f' byte={byte} ' in first[0])
            print(f'{mode} op={op} byte={byte} masked={accepted} exit={result.returncode}',*first,flush=True)
            if not ok:
                raise RuntimeError(result.stdout)
    print('PASS only explicitly dead regions may differ')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pc', type=Path)
    main(p.parse_args().pc)
