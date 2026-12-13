#!/usr/bin/env python3
"""Exercise the actual diagnostic comparator on private copies of one host pair."""
from pathlib import Path
import argparse
import re
import shutil
import subprocess
import sys
import tempfile


def main(folder):
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        candidate = scratch/'candidate.log'
        manifest = scratch/'manifest.json'
        text = (folder/'candidate.log').read_text()
        args = [sys.executable, '-B', str(Path(__file__).with_name('board_suite.py')),
                'compare', '--host', '--config', 'planned', str(folder/'reference.log'), str(candidate)]

        def check(name, body, ok=False):
            if not ok and body == text and name != 'no manifest':
                raise AssertionError('mutation missing: ' + name)
            candidate.write_text(body)
            result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            print(name, 'exit', result.returncode, flush=True)
            print(result.stdout, end='')
            if result.returncode != (0 if ok else 1) or ('PASS 1790' in result.stdout) != ok or (
                    not ok and 'FAIL ' not in result.stdout and 'FIRST_DIFF sample=0 op=328' not in result.stdout):
                raise AssertionError(name)
        check('no manifest', text)
        shutil.copyfile(folder/'manifest.json', manifest)
        check('clean pair', text, True)
        check('dirty', text.replace('overlay_dirty=0','overlay_dirty=1',1))
        check('wrong head', re.sub('overlay_head=[a-f0-9]{40}', 'overlay_head='+'f'*40, text, count=1))
        for field in ['skip', 'partial']:
            check(field, re.sub(' '+field+'=[1-9][0-9]* ', ' '+field+'=0 ', text, count=1))
        check('live op 328', re.sub(r'(?m)^(GEMM_OP 0,328,\d+,\d+,\d+,)([0-9a-f]{8}),',
              lambda m: m[1]+format(int(m[2],16)^1,'08x')+',',text,count=1))
        print('PASS clean planned pair, 6 rejected corruptions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair',type=Path)
    main(parser.parse_args().pair)
