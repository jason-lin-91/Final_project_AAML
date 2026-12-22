"""Verify a retrieved v4 board run against the measured Git object and baseline."""
import argparse
from pathlib import Path
import hashlib
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
FIRST = '729ca0c34ab1ccee206fbec2db7e36793041315c'
HZ = 65_000_000
BASELINE = '7788ec0bd9067149dabac5c1e3b2c6e89db9b0f99b08c146094ec49382f650ce'
MODEL = '8cf3d6968b5d58fb2cef9fc25cbcfbf30cf7bbd950e1e7ceb0860980d204d07a'


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source_manifest(commit):
    # Read exact blobs. Do not depend on the local working tree.
    out = subprocess.check_output(['git', 'ls-tree', '-r', '-z', commit, '--',
                                   'Platform', 'tflite-micro', 'tools/attention/inputs.sha256'], cwd=ROOT)
    names = {}
    with subprocess.Popen(['git', 'cat-file', '--batch'], cwd=ROOT, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as git:
        for line in out.split(b'\0')[:-1]:
            meta, path = line.split(b'\t', 1)
            oid = meta.split()[-1]
            git.stdin.write(oid+b'\n')
            git.stdin.flush()
            hdr = git.stdout.readline().split()
            check(hdr[:2] == [oid, b'blob'], 'source tree blob')
            body = git.stdout.read(int(hdr[2]))
            check(git.stdout.read(1) == b'\n', 'blob size')
            names[path.decode()] = hashlib.sha256(body).hexdigest()
    check(git.returncode == 0, 'git cat-file')
    return names


def parse(data):
    text = data.decode(errors='replace').replace('\r', '')
    check(text.count('main> t') == 1 and text.count('STAGE complete') == 1, 'menu/exit')
    run = text.split('main> t')[1].split('main>')[0]
    check('PROFILE_BEGIN' not in run and 'Invoke failed' not in run and '[FAIL]' not in run, 'invoke')
    check(run.count('Total PASS: 5\nTotal FAIL: 0') == 1, 'checker summary')
    check(re.findall(r'Running Test Case (\d+)', run) == list('01234'), 'case order')
    check(re.findall(r'^\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.$', run, re.M)
          == list('01234'), 'goldens')
    lines = [x for x in run.splitlines() if 'Output[' in x]
    check(len(lines) == 10 and all(f'Output[{i%2}]: Actual=' in x and ', Golden=' in x and
          x.endswith(' [PASS]') for i,x in enumerate(lines)), 'output flags')
    numbers = re.findall(r'^Output\[([01])\]: Actual=(-?\d+\.\d{6}), Golden=(-?\d+\.\d{6}) \[PASS\]$',
                         run, re.M)
    rows = re.findall(r'^Cycles: (\d+)\nTime \((\d+) Hz\): (\d+) ms$', run, re.M)
    check(len(rows) == 6 and run.count('Total for 5 samples:\nCycles: '+rows[-1][0]+'\n') == 1,
          'missing cycle count')
    cycles = [int(c) for c,_,_ in rows]
    check(sum(cycles[:5]) == cycles[-1] and all(c > 0 for c in cycles), 'sum')
    check(all(int(hz) == HZ and int(ms) == int(c)*1000//HZ for c,hz,ms in rows), 'clock')
    return text, numbers, cycles


def check_board(d, name, manifest, commit, reference, allow_partial=False):
    flags = {'cap': (0,0), 'table': (1,0), 'packed': (1,1)}
    table, packed = flags[name]
    for line in (d/'board.sha256').read_text().splitlines():
        expected, filename = line.split('  ',1)
        check(sha(d/filename) == expected, 'retrieval '+filename)
    for filename, expected in [('started',commit), ('sent','t'), ('exit.code','0')]:
        check((d/filename).read_text() == expected+'\n', filename)
    source = (d/'source.sha256').read_text().splitlines()
    check(len(source) == len(manifest) and all(manifest.get(p) == h for h,p in
          (s.split('  ',1) for s in source)) and len(set(source)) == len(source), 'source files')
    log = d/'board.log'
    text, numbers, rows = parse(log.read_bytes())
    check('Source commit '+commit in text and 'STAGE source verified' in text and
          'STAGE make prog' in text and 'STAGE make run' in text, 'workflow')
    check(text.index('STAGE source verified') < text.index('STAGE make prog') <
          text.index('STAGE make run') < text.index('main> t') < text.index('STAGE complete'),
          'unexpected stage order')
    check('USE_SOFTWARE_CFU=0' in text and 'PROJECT_CONFIG=project.mk' in text, 'configuration')
    fw=(d/'firmware.txt').read_text()
    check(re.fullmatch('app SHA256 [a-f0-9]{64}\\nembedded model SHA256 '+MODEL+'\\n',fw)
          and fw in text, 'model')
    check('All user specified timing constraints are met' in text, 'timing')
    bit = set(re.findall(r'^([a-f0-9]{64})  build/out.bit$',text,re.M))
    check(len(bit)==1,'bitstream')
    build = (d/'build.log').read_text(errors='replace')
    units = [x for x in (build+'\n'+text).splitlines() if ' -c project/attention_norm.cc ' in x]
    required = ['-DATTENTION_'+k+'=1' for k in ['FIXED','LUT','TAIL','LAYOUT','NORM']]
    required += [f'-DATTENTION_TABLE={table}', f'-DATTENTION_CFU={packed}', '-DUSE_NPU=1',
                 '-ffp-contract=off']
    check(units and all(set(required).issubset(x.split()) for x in units), 'compile flags')
    check('error:' not in build and ' -c project/attention_norm.cc ' in build, 'build')
    opcodes=set()
    for line in (d/'custom.txt').read_text().splitlines():
        addr,word,op,scope=line.split()
        w=int(word,16)
        check((w & 0x707f)==0x500b and (w>>25)==int(op) and
              scope in ('attention::norm_start','attention::norm_prepare'),'custom instruction')
        opcodes.add(int(op))
    check(opcodes == ({0,1,2,3,8,9,10,11} if packed else set()),'firmware opcode set')
    check(len(reference)==10, 'missing baseline numbers')
    print(name,commit,'5/5',sha(log))
    if numbers == reference:
        print('10/10 printed values match clean baseline')
    else:
        # The official checker compares before calling printf("%.6f").
        # Do not turn a damaged decimal printout into a numerical pass.
        run=text.split('main> t')[1].split('main>')[0]
        fields='\n'.join(s for s in run.splitlines() if 'Output[' in s)
        check(allow_partial and name!='packed' and not numbers and
              run.count('\x00')==fields.count('\x00')==140 and
              hashlib.sha256(fields.encode()).hexdigest()==
              'd7d61afd6a2ab16f8a9e83e20f1b22fcc842dae7d8fab28b738de4e0b6beb601',
              'missing or changed decimal fields in '+name)
        print('WARNING: status and cycles only. Decimal fields contain NUL, numerical check unavailable.')
    for i,c in enumerate(rows):
        print('total' if i==5 else i, c, f'{c/HZ:.6f}s')
    return rows[-1], bit.pop()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--commit',default=FIRST)
    parser.add_argument('--allow-damaged-control-print',action='store_true',
                        help='Allow only known corrupt control decimals for status and timing')
    parser.add_argument('--runs',nargs='+',choices=('packed','table','cap'),default=['packed','table','cap'])
    a=parser.parse_args()
    check(re.fullmatch('[a-f0-9]{40}',a.commit), 'commit format')
    base=a.folder/'baseline.log'
    check(sha(base)==BASELINE,'baseline')
    _,numbers,rows=parse(base.read_bytes())
    check(rows[-1]==2759873780,'baseline total')
    times={'base':rows[-1]}
    bitstreams=set()
    manifest=source_manifest(a.commit)
    for name in a.runs:
        d=a.folder if name=='packed' else a.folder/name
        total,bit=check_board(d,name,manifest,a.commit,numbers,a.allow_damaged_control_print)
        times[name]=total
        bitstreams.add(bit)
    check(len(bitstreams)==1,'bitstream changed')
    print('Shared image',bitstreams.pop())
    for name,cycles in times.items():
        print(name,cycles,f'{cycles/HZ:.6f}s',f'{times["base"]/cycles:.4f}x vs original branch',
              'under 30s' if cycles < 30*HZ else 'at least 30s')


if __name__=='__main__':
    main()
