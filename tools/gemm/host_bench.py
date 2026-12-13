#!/usr/bin/env python3
"""Serial, paired CPU-only timings of the host operator bodies, after run_pc_all.sh."""
import argparse
import csv
import gzip
import json
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from pc_suite import CACHE, MODEL, CXX, candidate, digest

ORDER = ['pure', 'int8', 'tile64', 'balanced', 'sprint', 'group64', 'group32', 'group16', 'all']
FAST = ['pure', 'group32', 'reduce32', 'packed32', 'fast32', 'fast64', 'fast16', 'fast125']
FFN1 = 'pure fast64 resident lanes wide4 wide clamp center skip stream residual mix'.split()
FINALISTS = ['pure', 'fast64', 'lanes', 'wide']
N = 5


def order_for(configs, iteration, confirm):
    if confirm:
        # A 4-treatment Williams square. Each column contains each config
        # once and each ordered pair of adjacent configs occurs once per block.
        if iteration == 0:
            return configs
        start = (iteration-1) % 4
        return [configs[(start+step) % 4] for step in (0, 1, 3, 2)]
    order = configs[iteration:]+configs[:iteration]
    return order if iteration%2 == 0 else list(reversed(order))


def save(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def measure(root, raw, exe, name, iteration, split=False):
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        folder = Path(tmp)
        args = argparse.Namespace(out=folder, cases=5)
        _, _, result = candidate(exe, raw, name, args)
        for suffix in ('-host.csv', '.log'):
            data = (folder/(name+suffix)).read_bytes()
            with gzip.open(root/'raw.txt.gz', 'ab') as stream:
                stream.write(f'=== {iteration}-{name}{suffix} ===\n'.encode())
                stream.write(data)
        if result != 'PASS':
            raise RuntimeError(f'{name} failed, see {root}')
        with (folder/(name+'-host.csv')).open() as f:
            rows = list(csv.DictReader(f))
        if [(int(r['sample']), int(r['op'])) for r in rows] != [
                (s, i) for s in range(5) for i in range(358)]:
            raise RuntimeError('incomplete operator timings')
        def subtotal(kind):
            group = [int(r['host_ns']) for r in rows if r['kind'] == kind]
            assert len(group) == (250 if kind == 'FULLY_CONNECTED' else 80)
            return sum(group)
        fc = subtotal('FULLY_CONNECTED')
        bmm = subtotal('BATCH_MATMUL')
        data = dict(iteration=iteration, config=name, fc_ns=fc, bmm_ns=bmm,
                    gemm_ns=fc+bmm, ops_ns=sum(int(r['host_ns']) for r in rows))
        if split:
            def fc_time(ops):
                selected = [r for r in rows if int(r['op']) in ops]
                if len(selected) != 5*len(ops) or any(
                        r['kind'] != 'FULLY_CONNECTED' for r in selected):
                    raise RuntimeError('unexpected FC positions')
                return sum(int(r['host_ns']) for r in selected)
            data['ffn1_ns'] = fc_time(range(46, 341, 42))
            data['late_ns'] = fc_time(range(256, 341, 42))
            data['qkv_ns'] = fc_time({i+42*l for l in range(8) for i in (17, 20, 28)})
        return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--confirm-ffn1', action='store_true', help='counterbalanced 12-round confirmation')
    group.add_argument('--ffn1', action='store_true', help='compare FFN1 and shared K=512 paths')
    group.add_argument('--fast', action='store_true', help='compare repeated-row and panel variants')
    args = parser.parse_args()
    configs = FFN1 if args.ffn1 else FAST if args.fast else ORDER
    rounds = 7 if args.ffn1 else N
    if args.confirm_ffn1:
        configs, rounds = FINALISTS, 12
    split = args.ffn1 or args.confirm_ffn1
    root = args.folder.resolve()
    out = root/('confirm' if args.confirm_ffn1 else 'host')
    out.mkdir(exist_ok=True)
    raw = CACHE/'traces'/(root/'mock-pc/trace_id.txt').read_text().strip()/'outputs.bin'
    if digest(raw) != (raw.parent/'digests').read_text()[:64]:
        raise RuntimeError('invalid reference trace')
    exes = {key: CACHE/'release'/key/'suite' for key in ['candidate','pure']}
    info = dict(machine=platform.machine(), system=platform.system(),
                compiler=subprocess.check_output(CXX+['--version'], text=True),
                model=digest(MODEL), reference=digest(raw), warmup=1, rounds=rounds, configs=configs)
    for name, file in exes.items():
        info[name] = digest(file)
        flags = (root/'mock-pc'/(name+'-build.log')).read_text().splitlines()
        info[name+'_build'] = flags[-1]
        if not flags[-1].startswith('build_id='):
            raise RuntimeError('missing release build logs')
    (out/'setup.json').write_text(json.dumps(info, indent=2)+'\n')
    (out/'raw.txt.gz').write_bytes(b'')
    rows = []
    for i in range(rounds+1):
        for name in order_for(configs, i, args.confirm_ffn1):
            rows.append(measure(out, raw, exes['pure' if name == 'pure' else 'candidate'], name, i, split))
        save(out/'rounds.csv', rows)
    medians = []
    for name in configs:
        data = [row for row in rows if row['config'] == name and row['iteration'] > 0]
        fields = ('fc_ns','bmm_ns','gemm_ns','ops_ns')
        if split:
            fields += ('ffn1_ns','late_ns','qkv_ns')
        entry = {k:statistics.median(r[k] for r in data) for k in fields}
        values = [r['gemm_ns'] for r in data]
        medians.append(dict(config=name, **entry, min_gemm_ns=min(values), max_gemm_ns=max(values)))
    for item in medians:
        item['host_gemm_ratio'] = round(medians[0]['gemm_ns']/item['gemm_ns'], 4)
        if split:
            target = item['config']
            for k in ['gemm', 'ffn1', 'qkv']:
                key = k+'_ns'
                item[k+'_vs_fast64'] = round(medians[1][key]/item[key], 4)
                def samples(name):
                    return [r[key] for r in rows if r['config'] == name and r['iteration']]
                pairs = list(zip(samples('fast64'), samples(target)))
                item[k+'_wins'] = sum(a>b for a,b in pairs)
                item[k+'_paired_median'] = round(statistics.median(a/b for a,b in pairs), 4)
        print(item['config'], item['gemm_ns'], item['host_gemm_ratio'])
    save(out/'summary.csv', medians)


if __name__ == '__main__':
    main()
