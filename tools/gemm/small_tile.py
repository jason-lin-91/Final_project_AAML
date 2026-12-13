#!/usr/bin/env python3
"""Check the FFN slot collision case with tile width below the 16-row stripe."""
from argparse import Namespace
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from pc_suite import CACHE, candidate, digest

if __name__ == '__main__':
    folder = Path(sys.argv[1]).resolve()/'mock-pc'
    trace = CACHE/'traces'/(folder/'trace_id.txt').read_text().strip()/'outputs.bin'
    assert digest(trace) == (trace.parent/'digests').read_text()[:64]
    _, _, result = candidate(CACHE/'release/candidate/suite', trace, 'all8',
                              Namespace(out=folder, cases=25))
    if result != 'PASS':
        raise SystemExit(1)
