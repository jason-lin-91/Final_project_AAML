#!/usr/bin/env python3
"""Offline regression tests for board_suite.compare using disposable log copies."""
from argparse import Namespace
from contextlib import redirect_stdout, nullcontext
from unittest.mock import patch
from io import StringIO
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

sys.dont_write_bytecode = True
import board_suite as board

EVIDENCE = board.HERE / 'evidence'
REFERENCE = (EVIDENCE / 'fast/scalar/reference.log').read_text()
CANDIDATE = (EVIDENCE / 'fast/scalar/candidate.log').read_text()
SUMMARY = re.compile(r'^GEMM sample=.*$', re.M)


def synthetic(config, summaries):
    """Simulate alternative firmware headers and counters for parser tests only."""
    text = CANDIDATE.replace('host reduce64 ', f'host {config} ')
    text = text.replace(board.switch_line('reduce64'), board.switch_line(config))
    return SUMMARY.sub(lambda match: next(summaries), text)


def handoff_rows():
    for row in SUMMARY.findall(CANDIDATE):
        c = {k: int(v) for k, v in (field.split('=') for field in row.split()[1:])}
        c.update(qkv_fills=0, qkv_hits=0, direct=0, plan_calls=178,
                 scratch_read=0, scratch_write=0, commands=c['commands'] - c['loads'],
                 loads=0, post_bytes=5 * c['write_bytes'] + c['bias_bytes'],
                 write_bytes=4 * c['write_bytes'], bias_bytes=0,
                 read_bytes=c['a_bytes'] + c['b_bytes'])
        yield 'GEMM ' + ' '.join(f'{key}={value}' for key, value in c.items())


def riscv(text):
    # Synthetic positive cycle fields exercise the UART parser only.
    text = re.sub(r'^(GEMM_OP .*,)0$', r'\g<1>1', text, flags=re.M)
    return text.replace(' host ', ' riscv ').replace('\n', '\r\n')


class GuardTest(unittest.TestCase):
    def check(self, candidate, ok=False, reference=REFERENCE, host=True, config=None,
              pc=None, diagnostic=None, synthetic_headers=False, manifest=None):
        with TemporaryDirectory() as tmp:
            args = Namespace(candidate=Path(tmp)/'candidate.log', reference=Path(tmp)/'ref.log',
                             host=host, config=config, pc=board.PC,
                             manifest=manifest or EVIDENCE/'fast/scalar/manifest.json')
            args.candidate.write_text(candidate)
            args.reference.write_text(reference)
            if pc is not None:
                args.pc = Path(tmp)/'changed.csv'
                args.pc.write_text(pc)
            output = StringIO()
            # Synthetic headers exercise the parser alone. Actual archived and
            # newly built pairs always go through the production verifier.
            guard = patch.object(board, 'verify_manifest') if synthetic_headers else nullcontext()
            with redirect_stdout(output), guard:
                code = board.compare(args)
        result = output.getvalue()
        self.assertEqual(code, 0 if ok else 1, result)
        self.assertEqual(len(re.findall('^PASS ', result, re.M)), int(ok), result)
        if diagnostic:
            self.assertIn(diagnostic, result)

    def test_archived_host_pairs(self):
        for name in ('mock-board-host/all', 'mock-board-host/sprint', 'fast/scalar', 'ffn1/scalar'):
            with self.subTest(name=name):
                folder = EVIDENCE / name
                self.check((folder/'candidate.log').read_text(), ok=not name.startswith('mock-board-host/'),
                           manifest=folder/'manifest.json',
                           reference=(folder/'reference.log').read_text())

    def test_other_presets_with_archived_pc_counters(self):
        for name in ('all8', 'balanced', 'sparse', 'reduce32', 'off'):
            with self.subTest(name=name):
                folder = EVIDENCE/'fast' if name == 'reduce32' else EVIDENCE
                rows = SUMMARY.findall((folder/'mock-pc'/f'{name}.log').read_text())
                text = synthetic(name, iter(rows))
                self.check(text, ok=True, config=name, synthetic_headers=True)
                if name == 'off':
                    self.check(text.replace('commands=0', 'commands=1', 1))
                    self.check(text.replace(rows[4], ''))

    def test_handoff(self):
        self.assertEqual(board.switches('handoff'), dict(
            MOCK=1, LEVEL=2, TILE=64, FOLD=1, REUSE=0, QKV=0, FFN=0, BMM_DIRECT=0,
            PLAN=1, WEIGHTS=0, SPARSE=1, SPARSE_ROWS=64, UNIQUE=1, CONSTANT=1, PANEL=0))
        text = synthetic('handoff', handoff_rows())
        self.check(text, ok=True, config='handoff', synthetic_headers=True)
        for key in ('direct', 'loads', 'post_bytes', 'scratch_read', 'panel', 'plan_calls'):
            with self.subTest(key=key):
                self.check(re.sub(rf' {key}=\d+', f' {key}={int(key != "post_bytes")}', text, 1), synthetic_headers=True)

    def test_missing_duplicate_or_invalid_dispatch(self):
        row = SUMMARY.findall(CANDIDATE)[2]
        self.check(SUMMARY.sub('', CANDIDATE))
        self.check(CANDIDATE, reference=REFERENCE + row + '\n')
        self.check(CANDIDATE + 'GEMM_ERROR driver sample=4 op=357\n')
        for change in ('', row + '\n' + row, row + ' fc=50', row + ' bogus=1',
                       row.replace('sample=2', 'sample=1'), row.replace('fc=50', ''),
                       row.replace('fc=50', 'fc=-1'), row.replace('bmm=16', 'bmm=16x')):
            with self.subTest(change=change):
                self.check(CANDIDATE.replace(row, change))

    def test_disabled_or_inconsistent_counters(self):
        for key in ('fc', 'bmm', 'commands', 'k_chunks', 'direct', 'plan_calls', 'qkv_hits', 'loads',
                    'folded', 'scans', 'macs', 'read_bytes', 'write_bytes', 'projection_rows'):
            with self.subTest(key=key):
                self.check(re.sub(rf' {key}=\d+', f' {key}=0', CANDIDATE, 1))
        portable = EVIDENCE/'ffn1/scalar'
        for key in ('lane_jobs', 'resident_jobs', 'skipped_macs'):
            with self.subTest(key=key):
                text = (portable/'candidate.log').read_text()
                self.check(re.sub(rf' {key}=\d+', f' {key}=1', text, 1),
                           reference=(portable/'reference.log').read_text())

    def test_riscv_parser_and_target_separation(self):
        ref, cand = riscv(REFERENCE), riscv(CANDIDATE)
        self.check(cand, reference=ref, host=False, ok=True, synthetic_headers=True)
        self.check(cand.replace('fc=50', 'fc=0', 1), reference=ref, host=False)
        self.check(cand, reference=ref)
        self.check(CANDIDATE, host=False)

    def test_configuration_and_checker(self):
        self.check(CANDIDATE, config='handoff')
        self.check(CANDIDATE.replace('GEMM_LEVEL=3', 'GEMM_LEVEL=0'))
        for prefix in ('TRACE_SOURCE', 'TRACE_SWITCHES', 'GEMM_BOARD', '[Status]', 'Total PASS'):
            with self.subTest(prefix=prefix):
                duplicate = next(line for line in CANDIDATE.splitlines() if line.startswith(prefix))
                self.check(CANDIDATE + duplicate + '\n')
        self.check(CANDIDATE + 'Total FAIL: 1\n')
        self.check(CANDIDATE + '[Status] public_test_2: FAIL with 1 errors.\n')
        self.check(CANDIDATE.replace('[PASS]', '[FAIL]', 1))

    def test_dirty_and_substituted_head(self):
        self.check(CANDIDATE.replace('overlay_dirty=0','overlay_dirty=1'),diagnostic='manifest')
        self.check(re.sub('overlay_head=[0-9a-f]{40}','overlay_head='+'f'*40,CANDIDATE),
                   diagnostic='manifest')
        self.check(CANDIDATE,manifest=EVIDENCE/'missing.json',diagnostic='missing.json')

    def test_pc_mismatch(self):
        csv = board.PC.read_text()
        fnv = next(line for line in csv.splitlines() if line.startswith('0,0,')).split(',')[-2]
        self.check(CANDIDATE, pc=csv.replace(fnv, f'{int(fnv, 16) ^ 1:08x}', 1),
                   diagnostic='PC_FIRST_DIFF sample=0 op=0')


if __name__ == '__main__':
    unittest.main()
