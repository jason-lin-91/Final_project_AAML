#!/usr/bin/env python3
"""Read completed PC logs and optional RV32 calibration. Never launches a benchmark."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
PENDING = '待量'
NA = '不適用'
DEFAULT = 'minimal,handoff,handoff_dead,fast64,fast64_dead,fastall,all,mix,wide,pure,off'
KINDS = ('quant', 'pack', 'probe', 'copy', 'l2', 'l3', 'load')
MACS = 3273991168


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def calibration(path):
    if not path:
        return None
    lines = [s.strip() for s in path.read_text().splitlines() if 'GEMM_COST' in s]
    require(len(lines) == 65 and
            re.fullmatch(r'GEMM_COST_BEGIN version=1 rounds=9 cases=7 hz=[1-9]\d*', lines[0]) and
            lines[-1] == 'GEMM_COST_END records=63', 'incomplete or mixed board calibration')
    rates = {kind: [] for kind in KINDS}
    expected = dict(quant=8192, pack=64*2048+2*(64+512)*512,
                    copy=4*2*64*512, l2=128, l3=128, load=128)
    for index, line in enumerate(lines[1:-1]):
        match = re.fullmatch(r'GEMM_COST round=(\d+) kind=([a-z0-9]+) units=(\d+) ticks=(\d+) base=(\d+)', line)
        require(match, 'malformed UART row: ' + line)
        r, key, units, ticks, base = match.groups()
        n, t, b = int(units), int(ticks), int(base)
        require(int(r) == index//7 and key == KINDS[(index%7+int(r))%7] and t > b > 0,
                'round, order, or counter error: ' + line)
        if key == 'probe':
            require(n >= 4*(125*64+93*1024) and (n-4*125*64) % 4096 == 0, 'hash units')
            expected.setdefault(key, n)
        require(expected[key] == n, 'unit mismatch: ' + line)
        rates[key].append((t-b)/n)
    print(f'calibration={path} SHA256={digest(path)} {lines[0]}', file=sys.stderr)
    for key, series in rates.items():
        print(key, 'min/median/max cycles per unit', min(series), median(series), max(series), file=sys.stderr)
    return {key: median(series) for key, series in rates.items()}


def read_counts(file, samples):
    name = file.stem
    text = file.read_text()
    cfg = re.findall(r'^config=(\w+) cases=(\d+) ', text, re.M)
    require(len(cfg) == 1 and cfg[0][0] == name, f'{file}: configuration mismatch')
    cases = int(cfg[0][1])
    require(samples <= cases <= 25, f'{file}: requested samples unavailable')
    trace = re.findall(r'^TRACE_OK sample=(\d+) ops=358$', text, re.M)
    status = re.findall(r'^\[Status\] public_test_(\d+): ALL OUTPUTS PASS\.$', text, re.M)
    require(list(map(int, trace)) == list(range(cases)) and list(map(int, status)) == list(range(5))
            and text.rstrip().endswith('Total PASS: 5\nTotal FAIL: 0')
            and not re.search(r'GEMM_ERROR|FIRST_DIFF|HARNESS_ERROR', text), f'{file}: trace/checker')
    summary = file.parent / 'summary.csv'
    if summary.exists():
        with summary.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r['config'] == name]
        require(len(rows) == 1 and rows[0]['exit'] == '0' and rows[0]['result'] == 'PASS',
                f'{file}: failed or missing summary')
    lines = [s for s in text.splitlines() if s.startswith('GEMM sample=')]
    require(len(lines) == (0 if name == 'pure' else cases), f'{file}: missing dispatch report')
    if name.endswith('_dead'):
        live = re.findall(r'^LIVE sample=(\d+) decisions=63 ignored=42 partial=25 '
                          r'compared=17582669 total=21907421$', text, re.M)
        require(list(map(int, live)) == list(range(cases)), f'{file}: live scope')
    root = name.split('_')[0]
    require(root != 'dot', 'L1 has register returns and needs a different accounting rule')
    level = 0 if name in ('pure', 'off') else 2 if root in ('minimal', 'handoff', 'tile', 'fold') else 3
    if '_l3' in name:
        level = 3
    total = Counter()
    counters = []
    for sample, line in enumerate(lines):
        fields = line.split()[1:]
        require(all(re.fullmatch(r'\w+=\d+', v) for v in fields), f'{file}: invalid counter')
        r = {k: int(v) for k, v in (field.split('=') for field in fields)}
        require(len(fields) == len(r) and r.pop('sample') == sample, f'{file}: duplicate or unordered counter')
        require(set('fc bmm commands loads read_bytes write_bytes a_bytes b_bytes bias_bytes '
                    'macs avoided_macs copy_bytes pack_bytes post_bytes direct skip partial'.split()) <= r.keys(),
                f'{file}: incomplete counters')
        if level == 0:
            require(not any(r.values()), f'{file}: off dispatched')
            continue
        require(r['fc'] == 50 and r['bmm'] == 16 and r['commands'] > r['loads'] and
                r['macs'] + r['avoided_macs'] == MACS and 0 <= r['direct'] <= 8 and
                r['read_bytes'] == r['a_bytes']+r['b_bytes']+r['bias_bytes'] and
                r['write_bytes'] > 0 and r['copy_bytes'] % 2 == 0, f'{file}: inconsistent dispatch')
        if root in {'handoff', 'fast64', 'fastall', 'wide', 'mix', 'rows32', 'reduce32'} or name == 'minimal_unique':
            require({'cpu_macs', 'probe_bytes'} <= r.keys() and r['probe_bytes'] > 0, f'{file}: missing scans')
        if name.endswith('_dead'):
            require((r['skip'], r['partial']) == (60, 3), f'{file}: incorrect dead-row plan')
        if level == 2:
            q, rem = divmod(r['write_bytes'], 4)
            bias = r['post_bytes'] - 5*q
            require(not rem and bias >= 0 and bias % 4 == 0 and not r['bias_bytes'],
                    f'{file}: L2 postprocessing accounting')
            r['quant'] = q
            r['hyp_bias'] = bias
        else:
            require(not r['post_bytes'], f'{file}: expected L3 with no CPU postprocessing')
        counters.append(r)
        if sample < samples:
            total.update(r)
    return level, total, counters


def verify_pair(name, left, right):
    require(len(left) == len(right), name+' L2/L3 different case counts')
    for sample, (l2, l3) in enumerate(zip(left, right)):
        expected = l2.copy()
        expected['write_bytes'] = expected.pop('quant')
        expected['bias_bytes'] = expected.pop('hyp_bias')
        expected['read_bytes'] += expected['bias_bytes']
        expected['post_bytes'] = 0
        diff = {k for k in expected.keys() | l3.keys() if expected.get(k) != l3.get(k)}
        require(not diff, f'{name} sample={sample}: unmatched L2/L3 counters {sorted(diff)}')
    print(f'PASS {name} vs {name}_l3 same schedule counters, {len(left)} samples', file=sys.stderr)


def evaluate(file, samples, rates):
    level, t, counters = read_counts(file, samples)
    row = dict(config=file.stem, samples=samples, level=level,
               quant_outputs=t['quant'], pack_bytes=t['pack_bytes'], probe_bytes=t['probe_bytes'],
               copy_bytes=t['copy_bytes'], commands=t['commands'], loads=t['loads'],
               device_macs=t['macs'], cpu_correction_macs=t['cpu_macs'],
               read_bytes=t['read_bytes'], write_bytes=t['write_bytes'],
               transpose_bytes=(8*samples-t['direct'])*2*8*125*64 if level else NA)
    # Only these five terms are calibrated. Do not turn missing data into zero.
    cpu = {}
    if level and rates:
        for key, amount in [('quant', t['quant']), ('pack', t['pack_bytes']),
                            ('probe', t['probe_bytes']), ('copy', t['copy_bytes'])]:
            cpu[key] = amount*rates[key]
        cpu['commands'] = ((t['commands']-t['loads'])*rates[f'l{level}'] +
                           t['loads']*rates['load'])
        cpu['cpu5'] = sum(cpu.values())
    for key in ('quant', 'pack', 'probe', 'copy', 'commands', 'cpu5'):
        row[key+'_cycles_est'] = round(cpu[key], 3) if cpu else (PENDING if level else NA)
    row.update(hw_extra_cycles=PENDING if level else NA, total_cycles=PENDING)
    # This changes only the output format. The number and shapes of all
    # matrix and load commands are held fixed, unlike a named L3 profile.
    row['if_l3_saved_write_bytes'] = 3*t['quant'] if level == 2 else NA
    row['if_l3_added_bias_bytes'] = t['hyp_bias'] if level == 2 else NA
    saved = NA
    if level == 2:
        saved = (round(cpu['quant']+(t['commands']-t['loads'])*(rates['l2']-rates['l3']), 3)
                 if rates else PENDING)
    row.update(if_l3_saved_cpu_cycles_est=saved, log_sha256=digest(file))
    return row, counters


def compare(base, trial):
    """Positive delta means the trial pays more CPU cycles for these five terms."""
    require(base['level'] and trial['level'], 'a non-GEMM baseline has no calibrated CPU model')
    saved_macs = base['device_macs'] - trial['device_macs']
    delta = per_mac = PENDING
    if trial['cpu5_cycles_est'] != PENDING:
        delta = round(trial['cpu5_cycles_est'] - base['cpu5_cycles_est'], 3)
        if saved_macs > 0:
            per_mac = delta / saved_macs
    if saved_macs <= 0:
        per_mac = NA
    print(f"{base['config']} -> {trial['config']} saved_device_macs={saved_macs} "
          f"extra_cpu_macs={trial['cpu_correction_macs']-base['cpu_correction_macs']} "
          f"extra_cpu5_cycles_est={delta} cpu5_delta_per_saved_mac={per_mac} "
          f"other_cpu_and_device_cycles={PENDING}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pc', action='append', type=Path, help='directory of PC logs, repeatable')
    p.add_argument('--profiles', default=DEFAULT)
    p.add_argument('--samples', type=int, choices=(5, 25), default=5)
    p.add_argument('--uart', type=Path, help='complete RV32 probe transcript, omitted for dry run')
    p.add_argument('--compare', nargs=2, action='append', default=[], metavar=('BASE', 'TRIAL'),
                   help='report CPU cost difference to stderr, repeatable')
    args = p.parse_args()
    roots = args.pc or [HERE.parent/'evidence/integration/pc']
    rates = calibration(args.uart)
    if rates is None:
        print('DRY RUN — 量化、壓縮、列掃描、memcpy、軟體命令單位 cycles 均待量', file=sys.stderr)
    results, locations, counters = {}, {}, {}
    for name in args.profiles.split(','):
        require(re.fullmatch(r'[a-z][a-z0-9_]*', name) and name not in results, 'profile list')
        matches = [root/(name+'.log') for root in roots if (root/(name+'.log')).is_file()]
        require(len(matches) == 1, f'{name}: expected one matching PC log, got {len(matches)}')
        locations[name] = matches[0].parent.resolve()
        results[name], counters[name] = evaluate(matches[0], args.samples, rates)
    for name in ('minimal', 'handoff'):
        if name in results and name+'_l3' in results:
            require(locations[name] == locations[name+'_l3'], 'L2/L3 pair must come from the same run')
            verify_pair(name, counters[name], counters[name+'_l3'])
    for a, b in args.compare:
        require(a in results and b in results and locations[a] == locations[b],
                'compare only profiles present in the same PC run')
        compare(results[a], results[b])
    writer = csv.DictWriter(sys.stdout, fieldnames=list(next(iter(results.values()))), lineterminator='\n')
    writer.writeheader()
    writer.writerows(results.values())


if __name__ == '__main__':
    main()
