#!/usr/bin/env python3
"""Recompute archived evidence. Only the Python standard library is required."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E = HERE/'evidence/integration'


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    manifest = ROOT/'REVIEW-SHA256.txt'
    if manifest.exists():
        entries = manifest.read_text().splitlines()
        for row in entries:
            check, name = row.split('  ',1)
            path = ROOT/name
            require(ROOT in path.resolve().parents and path.is_file() and sha(path) == check, name)
        print('PASS bundle checksums', len(entries))
    else:
        require((ROOT/'.git').exists(), 'missing bundle manifest')
    import board_suite as board
    import compare_profiles
    import live_table
    import manifest_guard
    import native_flow
    import recheck_planner
    import verify_plans
    from scalar import recheck

    recheck_planner.main(HERE/'evidence/guard')
    for system in ('mac','linux'):
        print('Rechecking', system)
        recheck.check(E/'scalar'/system)
    native = E/'native-final'
    m = json.loads((native/'manifest.json').read_text())
    require(m['native_flow_sha256'] == sha(HERE/'native_flow.py'), 'native driver')
    require(m['reference_csv_sha256'] == sha(E/'pc/reference.csv'), 'trace manifest')
    for name,expected in m['source_sha256'].items():
        p = ROOT/name.replace('Platform/build/sw/src/', 'tflite-micro/')
        if name.endswith('/project.mk'):
            p = HERE/'minimal.mk'
        elif name.endswith('/native_host.cc'):
            p = HERE/'native_host.cc'
        require(sha(p) == expected, name)
    for mode in ('plain','counters','observed','off'):
        log = native/(mode+'.log')
        require(m['results'][mode]['log_sha256'] == sha(log), str(log))
        native_flow.verify(log.read_text(),mode)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(E/'pc',root/'pc')
        verify_plans.main(root)
        require((root/'plans.csv').read_bytes() == (E/'plans.csv').read_bytes(), 'plan totals')
    compare_profiles.verify(E/'profiles')
    for directory, configs, cases in [(E/'pc',verify_plans.RUN,25),
                                      (E/'profiles',compare_profiles.CONFIGS,5)]:
        with tarfile.open(directory/'profiles.tar.gz','r:gz') as tar:
            require(sorted(tar.getnames()) == sorted(n+'-host.csv' for n in ['reference']+configs),
                    'unexpected profiles')
            for name in ['reference']+configs:
                if name.startswith('fault_'):
                    continue
                with io.TextIOWrapper(tar.extractfile(name+'-host.csv')) as f:
                    positions = [(int(r['sample']),int(r['op'])) for r in csv.DictReader(f)]
                require(positions == [divmod(i,358) for i in range(cases*358)], name+' raw records')
        args = [sys.executable,'-B',str(HERE/'cost/model.py'),'--pc',str(directory)]
        if cases == 5:
            args += ['--profiles',','.join(configs)]
        result = subprocess.run(args, capture_output=True, check=True)
        saved = (directory if cases == 5 else E)/'cost.csv'
        require(result.stdout == saved.read_bytes(), 'workload table')
    print('PASS host profiles, operator order and workload totals')

    pair = E/'planned'
    m = json.loads((pair/'manifest.json').read_text())
    require(m['overlay_changes']==[] and m['plan_sha256']==live_table.signature(), 'plan source')
    for key, base in [('overlay_sha256',ROOT/'Platform/sw'), ('tools_sha256',HERE)]:
        for name, value in m[key].items():
            require(sha(base/name)==value, 'staged file '+name)
    keys = manifest_guard.STAGED | {'plan_sha256'}
    expected = hashlib.sha256(json.dumps({k:m[k] for k in keys},sort_keys=True).encode()).hexdigest()[:16]
    require(expected == m['pair_id'], 'pair ID')
    pc = board.pc_reference(board.PC)
    for role in ('reference','candidate'):
        path = pair/(role+'.log')
        pair_id,config,observed,pos,_,ok = board.parse(path,role,'host')
        candidate = role == 'candidate'
        name = 'planned' if candidate else 'original'
        required = 'TRACE_SOURCE base='+board.BASE
        if candidate:
            required += ' overlay_head='+m['overlay_head']+' overlay_dirty=0'
        require([s for s in path.read_text().splitlines() if s.startswith('TRACE_SOURCE')] == [required],
                role+' source')
        require(ok and config == name and pair_id == expected and list(pos) == m['dump'], role+' headers')
        require(observed == (live_table.expected_hashes(board.PC,pc) if candidate else pc), role+' hashes')
    print('PASS diagnostic pair against archived files. Git ancestry requires the original repository.')
    print('PASS offline review')


if __name__ == '__main__':
    main()
