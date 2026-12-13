#!/usr/bin/env python3
"""Replay recorded timings in a temporary directory. No build, inference or shared cache."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import host_bench as bench
from pc_suite import digest, official_ok

EVIDENCE = Path(__file__).resolve().parent / 'evidence'


def recording(path):
    with gzip.open(EVIDENCE/path/'raw.txt.gz', 'rt') as f:
        data = f.read()
    return dict(re.findall(r'^=== (\d+-\S+) ===\n(.*?)(?=^=== \d+-|\Z)', data, re.M | re.S))


class DispatchTest(unittest.TestCase):
    def test_all_recorded_suites(self):
        for path, expected in [('host', 54), ('fast/host', 48), ('ffn1/host', 96),
                               ('ffn1/confirm', 52)]:
            logs = {k:v for k,v in recording(path).items() if k.endswith('.log')}
            self.assertEqual(len(logs), expected)
            for key, log in logs.items():
                bench.check_dispatch(key.split('-')[1][:-4], log)

    def test_single_bad_sample_with_correct_output(self):
        data = recording('ffn1/confirm')
        for name, old, new in [
                ('wide', 'panel=1', 'panel=0'),
                ('wide', 'lane_jobs=896', 'lane_jobs=0'),
                ('wide', 'lane_jobs=896', 'lane_jobs=895'),
                ('wide', 'resident_jobs=896', 'resident_jobs=0'),
                ('lanes', 'lane_jobs=512', ''),
                ('lanes', 'lane_jobs=512', 'lane_jobs=0 lane_jobs=512'),
                ('lanes', 'sample=0 fc=', 'sample=1 fc='),
                ('lanes', 'GEMM sample=', 'removed sample='),
                ('fast64', 'panel=1', 'panel=1 lane_jobs=1'),
                ('fast64', 'panel=1', 'panel=1 clamped=1'),
                ('fast64', 'fc=50', 'fc=0'),
                ('fast64', 'commands=', 'ignored='),
                ('pure', 'config=pure', 'config=wide'),
                ('pure', 'config=pure', 'GEMM sample=0\nconfig=pure')]:
            with self.subTest(name=name, replacement=new):
                log = data['0-'+name+'.log'].replace(old, new, 1)
                self.assertTrue(official_ok(log, 5))
                with self.assertRaisesRegex(RuntimeError, 'timing unavailable'):
                    bench.check_dispatch(name, log)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root/'cache'
        self.pc = self.root/'mock-pc'
        self.out = self.root/'confirm'
        self.pc.mkdir()
        self.out.mkdir()
        (self.out/'summary.csv').write_text('previous run')
        (self.pc/'trace_id.txt').write_text('fixture\n')
        self.raw = self.cache/'traces/fixture/outputs.bin'
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(b'trace')
        (self.raw.parent/'digests').write_text(digest(self.raw))
        for name in ('candidate', 'pure'):
            exe = self.cache/'release'/name/'suite'
            exe.parent.mkdir(parents=True)
            exe.write_text(name)
            (self.pc/(name+'-build.log')).write_text(
                f'compiled\nbinary_sha256={digest(exe)}\nbuild_id={"a"*64}\n')

    def invoke(self, candidate):
        with patch.object(bench, 'CACHE', self.cache), patch.object(bench, 'MODEL', self.raw), \
                patch.object(bench.subprocess, 'check_output', return_value='fixture'), \
                patch.object(bench, 'candidate', candidate), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(sys, 'argv', ['host_bench.py', str(self.root), '--confirm-ffn1']):
            bench.main()

    def test_legacy_and_mismatched_builds_leave_results_untouched(self):
        for path, replacement in [(self.pc/'candidate-build.log', 'build_id='+'a'*64+'\n'),
                                  (self.cache/'release/pure/suite', 'wrong pure'),
                                  (self.cache/'release/candidate/suite', 'wrong candidate')]:
            with self.subTest(path=path):
                old = path.read_text()
                path.write_text(replacement)
                with self.assertRaisesRegex(RuntimeError, 'binary SHA-256'):
                    self.invoke(self.fail)
                path.write_text(old)
                self.assertFalse(list(self.root.glob('confirm-incomplete-*')))
                self.assertEqual(list(self.out.iterdir()), [self.out/'summary.csv'])
                self.assertEqual((self.out/'summary.csv').read_text(), 'previous run')

    def replay(self, data):
        order = iter(k[:-4] for k in data if k.endswith('.log'))
        def candidate(exe, raw, name, args):
            key = next(order)
            self.assertEqual(key.split('-')[1], name)
            role = 'pure' if name == 'pure' else 'candidate'
            # A concurrent build must not change later measurements.
            (self.cache/'release'/role/'suite').write_text('relinked')
            self.assertEqual(exe.read_text(), role)
            for suffix in ('.log', '-host.csv'):
                (args.out/(name+suffix)).write_text(data[key+suffix])
            return name, 0, 'PASS'
        self.invoke(candidate)
        self.assertIsNone(next(order, None))

    def test_verified_snapshots_reproduce_confirmation(self):
        self.replay(recording('ffn1/confirm'))
        setup = json.loads((self.out/'setup.json').read_text())
        for name in ('candidate', 'pure'):
            record = (self.pc/(name+'-build.log')).read_text().splitlines()
            self.assertEqual('binary_sha256='+setup[name], record[-2])
            self.assertEqual(setup[name+'_build'], record[-1])
        for name in ('summary.csv', 'rounds.csv'):
            self.assertEqual((self.out/name).read_bytes(), (EVIDENCE/'ffn1/confirm'/name).read_bytes())

    def test_late_fallback_stops_before_publishing(self):
        data = recording('ffn1/confirm')
        data['12-wide.log'] = data['12-wide.log'].replace('lane_jobs=896', 'lane_jobs=0', 1)
        with self.assertRaisesRegex(RuntimeError, 'wide timing unavailable.*lane_jobs'):
            self.replay(data)
        self.assertEqual((self.out/'summary.csv').read_text(), 'previous run')
        stage, = self.root.glob('confirm-incomplete-*')
        self.assertFalse((stage/'summary.csv').exists())
        with gzip.open(stage/'raw.txt.gz', 'rt') as f:
            self.assertIn(data['12-wide.log'], f.read())


if __name__ == '__main__':
    unittest.main()
