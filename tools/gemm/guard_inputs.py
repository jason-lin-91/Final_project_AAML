#!/usr/bin/env python3
"""Exercise 20 more synthetic inputs using the existing checker in an isolated build."""
import argparse
import csv
import difflib
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import pc_suite as pc

# Change only synthetic data generation in a build-local copy of suite_main.
STRESS = '''      const int f = sample-5;
      int length = 0;
      for (int j = 0; j < kTokens; ++j) {
        const unsigned z = next_token(&state);
        bool keep = f < 5 ? true : f < 10 ? j >= kTokens-kLengths[f] :
                    f < 15 ? (j+f) % (f-8) != 0 : j < kLengths[f];
        length += keep;
        mask->data.i32[j] = keep;
        // Repeated IDs, alternating extremes, last token outlier,
        // left padding, holes and masked positions with nonzero filler.
        ids->data.i32[j] = f == 0 ? 0 : f == 1 ? vocab-1 : f == 2 ? 101 :
            f == 3 ? (j % 2 ? vocab-1 : 0) : f == 4 ? (j==124 ? 102 : 101) :
            !keep && f < 15 ? 0 : z%vocab;
      }
'''


def inputs(path):
    with path.open() as f:
        digests = [r['sha256'] for r in csv.DictReader(f) if r['op'] == '-1']
    if len(digests) != 50:
        raise ValueError('expected 25 input pairs')
    return list(zip(digests[::2], digests[1::2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    folder = args.root.resolve()/'stress'
    folder.mkdir(exist_ok=True, parents=True)
    source = (pc.HERE/'suite_main.cc').read_text()
    a = source.index('      const int length = kLengths')
    b = source.index('      std::printf("synthetic=', a)
    changed = (source[:a]+STRESS+source[b:]).replace('0x41414d4c', '0xDEC01326')
    pc.CACHE = pc.ROOT/'Platform/build/gemm-stress'
    pc.HERE = pc.CACHE/'harness'
    pc.HERE.mkdir(exist_ok=True, parents=True)
    pc.put(pc.HERE/'suite_main.cc', changed.encode())
    (folder/'harness.diff').write_text(''.join(difflib.unified_diff(
        source.splitlines(True), changed.splitlines(True), 'suite_main.cc', 'stress/suite_main.cc')))
    sys.argv = ['pc_suite.py', '--out', str(folder), '--configs',
                'off,fast64,wide,mix,portable,chain,handoff,handoff_planner,wide_planner',
                '--parallel', '2', '--jobs', str(args.jobs)]
    if pc.main():
        raise RuntimeError('stress suite failed')
    base = inputs(args.root/'mock-pc/reference.csv')
    stress = inputs(folder/'reference.csv')
    if base[:5] != stress[:5] or len(set(stress)-set(base)) != 20:
        raise ValueError('expected five unchanged fixtures and 20 additional inputs')
    print('PASS five original fixtures and 20 additional input pairs')


if __name__ == '__main__':
    main()
