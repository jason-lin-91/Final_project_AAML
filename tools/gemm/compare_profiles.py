#!/usr/bin/env python3
"""Collect matched L2/L3 workload counters only, without running the board probe."""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import pc_suite as pc
from account import load, reports, require

CONFIGS = ['minimal','minimal_l3','minimal_plan','minimal_sparse','minimal_unique','handoff','handoff_l3']
# Replace only harness configuration. Same driver, decoder and kernels as pc_suite.
PROFILE = """
  const char* suffix = nullptr;
  gemm::Config cfg = {};
  cfg.level = std::strstr(argv[4], "_l3") ? 3 : 2;
  cfg.tile = 64;
  cfg.fold = true;
  const bool full = !std::strncmp(argv[4], "handoff", 7);
  cfg.constant = full;
  cfg.unique = full || !std::strcmp(argv[4], "minimal_unique");
  cfg.sparse = cfg.unique || !std::strcmp(argv[4], "minimal_sparse");
  cfg.sparse_rows = 64;
  cfg.plan = cfg.sparse || !std::strcmp(argv[4], "minimal_plan");
  require(gemm::configure(cfg), "bad comparison cfg");
"""


def verify(out):
    rows = {(r['config'], r['sample']): r for r in reports(out, 5, CONFIGS)}
    for i in range(5):
        a = rows['minimal',i]
        require(dict(a,config='minimal_plan',plan_calls=178) == rows['minimal_plan',i],
                'unexpected change from plan interface')
        for name in ('minimal','handoff'):
            l2, l3 = rows[name,i],rows[name+'_l3',i]
            for k in l2:
                if k not in ('config','bias_bytes','write_bytes','read_bytes','post_bytes',
                             'tensor_bytes','device_bytes'):
                    require(l2[k] == l3[k], name+' unexpected L3 change '+k)
            require(l2['write_bytes']==4*l3['write_bytes'] and not l2['bias_bytes']
                    and not l3['post_bytes'] and l2['post_bytes']==5*l3['write_bytes']+l3['bias_bytes'],
                    'quantization payload mismatch')
    print('PASS 7 matched profiles, 5 x 358 operator bytes, L2 and L3 payloads and schedules')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    if not args.verify_only:
        body = (pc.HERE/'suite_main.cc').read_text()
        first = body.index('  const char* suffix = ')
        last = body.index('#else',first)
        pc.HERE = pc.CACHE/'counter-profile'
        pc.HERE.mkdir(exist_ok=True,parents=True)
        pc.put(pc.HERE/'suite_main.cc',(body[:first]+PROFILE+body[last:]).encode())
        sys.argv = ['pc_suite.py','--out',str(args.out),'--cases','5','--parallel','2',
                    '--configs',','.join(CONFIGS)]
        if pc.main():
            raise RuntimeError('profile validation failed')
    verify(args.out)


if __name__ == '__main__':
    main()
