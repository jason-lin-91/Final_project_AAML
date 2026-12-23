"""V6 Mac regression checks. Rebuild shared host objects with combined.py first."""
import argparse
import re
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from v5 import check as prev

c, m, v = prev.c, prev.m, prev.v
check = v.check
modes = dict(control=(), overlap=('OVERLAP',), stats=('NORM_STATS',),
             both=('NORM_STATS', 'OVERLAP'),
             legacy=('NORM_STATS', 'OVERLAP', 'MOCK_LEGACY_NORM'))


def add_counts(src):
    m.audit_overlay(src)
    anchor = '    require(op == 358, "coverage");'
    data = src.read_text()
    check(data.count(anchor) == 1, 'coverage anchor')
    code = r"""
#if ATTENTION_NORM_STATS
    std::printf("STATS sample=%d rows=%u loads=%u\n", sample,
                attention::norm_stats_rows(), attention::norm_table_loads());
#endif"""
    src.write_text(data.replace(anchor, anchor + code))


def verify_counts(body, opts, n, drift):
    stats = [tuple(map(int, row)) for row in re.findall(
        r'^STATS sample=(\d+) rows=(\d+) loads=(\d+)$', body, re.M)]
    if 'NORM_STATS' not in opts:
        check(not stats, 'disabled')
        return
    check(len(stats) == n, 'stats coverage')
    enabled = not drift and 'MOCK_LEGACY_NORM' not in opts
    for i, (sample, rows, loads) in enumerate(stats):
        check(i == sample and rows == (1875*(i+1) if enabled else 0), 'stats rows')
        if enabled:
            check(0 < loads <= rows, 'invalid cache activity')
            if i == 4:
                check(loads == 1005, 'five-case table load count')
            if i == 24:
                check(loads == 1005+3806, 'synthetic table load count')
        else:
            check(loads == 0, 'unexpected cache activity')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--trace', type=Path)
    ap.add_argument('--mode', choices=list(modes), required=True)
    args = ap.parse_args()
    v.check_inputs()
    check(len(m.COMMON) == 151, 'compile the Mac objects first')
    c.check_patches(m.COMMON)
    out = args.out.resolve()/args.mode
    out.mkdir(parents=True, exist_ok=False)
    opts = prev.base_cfg + ('PACK_SUM', 'QK') + modes[args.mode]
    def run(label, *args):
        with (out/(label+'.log')).open('w') as log:
            return v.run(args, log)
    with tempfile.TemporaryDirectory(dir=v.BUILD) as wd, (out/'build.log').open('w') as log:
        tmp = Path(wd)
        add_counts(tmp/'audit_v4.cc')
        trace = args.trace.resolve() if args.trace else tmp/'reference.trace'
        if not args.trace:
            m.build(tmp/'reference', m.PROJECT, (), True, log)
            c.exp.verify_trace(run('ref',tmp/'reference',v.MODEL,trace,'record',25,-1),())
        check(v.digest(trace) == c.exp.TRACE_HASH, 'trace hash')
        expected,hits = prev.oracle(trace)
        c.isa_build(tmp,tmp/'runner',opts,False,log)
        raw = run('runner',tmp/'runner',v.MODEL)
        values = m.outputs(raw,2)
        rounds = raw.split('ROUND ')[1:]
        cmds = [prev.commands(q) for q in rounds]
        check(values[:10] == values[10:] and len(cmds) == 2 and
              len(cmds[0]) == 321 and cmds[0] == cmds[1], 'runner repeats')
        print(args.mode, 'runner 2 x 5, 321 commands each PASS',flush=True)
        def audit(label,binary,count=25,poison=-1,drift=False):
            body = run(label,tmp/binary,v.MODEL,trace,'drift' if drift else 'compare',count,poison)
            result = prev.validate(body, opts, count, poison, expected, hits, values[:10], drift)
            verify_counts(body, opts, count, drift)
            if label == 'isa':
                check(len(prev.commands(body)) == 1598 and
                      prev.commands(body)[:321] == cmds[0], 'matrix jobs')
            return result
        c.isa_build(tmp,tmp/'isa',opts,True,log)
        internals = audit('isa','isa')
        print(args.mode, '25 x 358, intermediates and dispatch PASS',flush=True)
        if args.mode == 'both':
            m.build(tmp/'audit',m.PROJECT,opts,True,log)
            for byte in (51,204):
                check(audit(f'poison-{byte}','audit',poison=byte) == internals,'poison')
            audit('drift','audit',5,drift=True)
            m.build(tmp/'san',m.PROJECT,opts,True,log,sanitize=True)
            check(audit('san','san',5,51) == internals[:5],'sanitizer')
            print(args.mode, '2 x 25 poison, 5 drift, 5 ASan/UBSan PASS',flush=True)
    v.check_inputs()
    print(args.mode, 'PASS',flush=True)

if __name__ == '__main__':
    main()
