#!/usr/bin/env python3
"""Offline mutations of a temporary fixture. Never edit evidence or build products."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
from verify import HERE, ROOT, SW, digest


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'fixture'
        shutil.copytree(HERE/'evidence/v2', self.folder)

    def run_check(self, ok=False, folder=None):
        cmd = [sys.executable, '-B', HERE/'check_evidence.py', folder or self.folder]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('PASS 24 configurations', result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('FAIL ', result.stderr)
            self.assertNotIn('PASS', result.stdout)

    def fixture(self):
        # Use the current rerun manifest only in the isolated test fixture.
        # This exercises the non-archive code path without rebuilding binaries.
        paths = [*sorted((SW/'project').glob('attention*')), SW/'project/tflm_ops.cc',
                 *sorted(HERE.glob('*.cc')), *sorted(HERE.glob('*.py')), HERE/'inputs.sha256']
        (self.folder/'sources.sha256').write_text(''.join(
            f'{digest(p)}  {p.relative_to(ROOT)}\n' for p in paths))
        self.run_check(ok=True)

    def test_versions(self):
        self.run_check(ok=True, folder=HERE/'evidence/v2')
        self.run_check()  # A relocated historical manifest is not a current run.
        self.fixture()
        path = self.folder/'sources.sha256'
        text = path.read_text()
        for changed in ['', text.split('\n', 1)[1], 'X'+text[1:], text+text]:
            with self.subTest(size=len(changed)):
                path.write_text(changed)
                self.run_check()

    def test_required_summary(self):
        self.fixture()
        path = self.folder/'summary.json'
        original = path.read_text()
        for field, name in [('guards', None), ('guards', 'isa'), ('guards', 'san'),
                            ('guards', 'poison-33'), ('guards', 'poison-cc'),
                            ('compare', 'fixed'), ('mac_us', 'v1'), ('median_us', 'v1')]:
            with self.subTest(field=field, name=name):
                data = json.loads(original)
                if name:
                    data[field]['unknown'] = data[field].pop(name)
                else:
                    data[field] = {}
                path.write_text(json.dumps(data))
                self.run_check()
        for field, value in [('trace_sha256', '0'*64), ('flags', ['-ffp-contract=fast'])]:
            with self.subTest(field=field):
                path.write_text(json.dumps(dict(json.loads(original), **{field: value})))
                self.run_check()

    def test_raw_records(self):
        self.fixture()
        for name, old, new in [
                ('isa', 'ISA_PROBE', 'missing'),
                ('isa', 'cumulative=32', 'cumulative=31'),
                ('isa', 'single=24 dense=8', 'single=23 dense=9'),
                ('isa', 'cumulative=400', 'cumulative=399'),
                ('isa', 'ISA_PROBE cumulative=16', 'ISA_PROBE\nISA_PROBE cumulative=16'),
                ('poison-33', 'poison=51', 'poison=204'),
                ('poison-cc', 'shared_heads=12', 'shared_heads=13'),
                ('san', 'histograms=126', 'histograms=0'),
                ('san', '3000375 PASS', '3000375 FAIL'),
                ('san', 'SETUP_US', 'runtime error: overflow\nSETUP_US'),
                ('v1', 'sample=24', 'sample=23'),
                ('fixed', 'TRACE_OK sample=0', 'FIRST_DIFF\nTRACE_OK sample=0'),
                ('norm', 'live=21907421', 'live=0'),
                ('drift', 'drift 5 -1', 'compare 5 -1'),
                ('drift', 'ignored=0', 'ignored=1'),
                ('reference', 'record 25', 'compare 25'),
                ('proof', 'PASS graph', 'FAIL graph'),
                ('runner-v1', 'ROUND 2', 'ROUND 1'),
                ('runner-all', 'Total FAIL: 0', 'Total FAIL: 1'),
                ('layout-unit', 'permutation=ok', 'permutation=bad'),
                ('layout-build', '-ffp-contract=off', '-ffp-contract=fast'),
                ('time-v1-0', 'HOST_INVOKE_US 1', 'HOST_INVOKE_US 0'),
        ]:
            with self.subTest(name=name, old=old):
                path = self.folder/(name+'.log')
                original = path.read_text()
                self.assertIn(old, original)
                path.write_text(original.replace(old, new))
                self.run_check()
                path.write_text(original)

    def test_missing_files_and_probe_rows(self):
        self.fixture()
        for name in ('proof', 'runner-all', 'drift', 'isa', 'no-model', 'time-v1-4'):
            with self.subTest(name=name):
                path = self.folder/(name+'.log')
                backup = path.rename(path.with_suffix('.bak'))
                self.run_check()
                backup.rename(path)
        path = self.folder/'isa.log'
        rows = path.read_text().splitlines(keepends=True)
        path.write_text(''.join(row for row in rows if not row.startswith('ISA_PROBE')))
        self.run_check()


if __name__ == '__main__':
    unittest.main()
