#!/usr/bin/env python3
"""Offline provenance regressions. Mutations use only temporary copies."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.dont_write_bytecode = True
import board_suite as board
import live_table
from manifest_guard import verify

EVIDENCE = board.HERE/'evidence'
PLAN_REV = '5989a448f19001f2519768e227a01c757cbeb5d2'


class ManifestTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'manifest.json'
        self.ref = Path(tmp.name)/'reference.log'
        self.cand = Path(tmp.name)/'candidate.log'
        self.copy('guard/scalar')

    def copy(self, name):
        folder = EVIDENCE/name
        for dest in (self.path, self.ref, self.cand):
            dest.write_bytes((folder/dest.name).read_bytes())
        self.data = json.loads(self.path.read_text())
        self.args = [self.data['config'], self.data['pair_id'], tuple(self.data['dump']), 'host']

    def check(self):
        verify(self.path, self.ref, self.cand, *self.args)

    def reseal(self, data):
        # Even when both headers and the ID are regenerated, Git must match.
        staged = {k: v for k, v in data.items() if k not in ('pair_id', 'target', 'scalar', 'compiler')}
        encoded = json.dumps(staged, sort_keys=True).encode()
        new = hashlib.sha256(encoded).hexdigest()[:16]
        self.path.write_text(json.dumps(dict(data, pair_id=new)))
        for log in (self.ref, self.cand):
            log.write_text(log.read_text().replace(self.args[1], new))
        self.args[1] = new

    def test_clean_archives(self):
        for name in ('guard/scalar', 'ffn1/scalar', 'fast/scalar'):
            with self.subTest(name=name):
                self.copy(name)
                self.check()

    def test_dirty_archives_and_dirty_header(self):
        self.cand.write_text(self.cand.read_text().replace('overlay_dirty=0', 'overlay_dirty=1'))
        with self.assertRaisesRegex(ValueError, 'candidate headers'):
            self.check()
        for name in ('mock-board-host/all', 'mock-board-host/sprint'):
            self.copy(name)
            with self.assertRaisesRegex(ValueError, 'dirty overlay'):
                self.check()

    def test_missing_or_ambiguous_manifest(self):
        self.path.unlink()
        with self.assertRaises(ValueError):
            self.check()
        self.path.write_text('{"base": "other",' + json.dumps(self.data)[1:])
        with self.assertRaisesRegex(ValueError, 'duplicate manifest key'):
            self.check()
        for key in self.data:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.path.write_text(json.dumps({k: v for k, v in self.data.items() if k != key}))
                self.check()

    def test_wrong_fields(self):
        for key, value in [('base', '0'*40), ('target', 'riscv'), ('config', 'off'),
                           ('dump', [-1, 0]), ('compiler', ''), ('scalar', 1),
                           ('overlay_changes', [' M app/gemm_driver.cc']),
                           ('features', dict(self.data['features'], MOCK=True)),
                           ('features', dict(self.data['features'], QKV=1))]:
            self.reseal(dict(self.data, **{key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check()

    def test_forged_pair_id(self):
        fake = '0'*16
        for log in (self.cand, self.ref, self.path):
            log.write_text(log.read_text().replace(self.args[1], fake))
        self.args[1] = fake
        with self.assertRaisesRegex(ValueError, 'pair ID mismatch'):
            self.check()

    def test_mixed_headers(self):
        for log in (self.ref, self.cand):
            text = log.read_text()
            for old, new in [(self.args[1], 'f'*16), (board.BASE, '0'*40),
                             ('dump=-1,-1', 'dump=0,1'), ('host', 'riscv'),
                             ('USE_SOFTWARE_CFU=1', 'USE_SOFTWARE_CFU=0')]:
                log.write_text(text.replace(old, new))
                with self.subTest(name=log.name, key=old), self.assertRaisesRegex(ValueError, 'headers'):
                    self.check()
            log.write_text(text)
        self.cand.write_text(text.replace(self.data['overlay_head'], '0'*40))
        with self.assertRaisesRegex(ValueError, 'headers'):
            self.check()

    def test_forged_revision_even_with_recomputed_id(self):
        old = self.data['overlay_head']
        for head in ('f'*40, PLAN_REV):
            self.cand.write_text(self.cand.read_text().replace(old, head))
            self.reseal(dict(self.data, overlay_head=head))
            with self.subTest(head=head), self.assertRaisesRegex(ValueError, 'Git'):
                self.check()
            old = head

    def test_incomplete_or_forged_files_even_with_recomputed_id(self):
        for key in ('overlay_sha256', 'tools_sha256'):
            for action in ('drop', 'change', 'extra'):
                data = deepcopy(self.data)
                files = data[key]
                path = next(iter(files))
                if action == 'drop':
                    del files[path]
                else:
                    files[path if action == 'change' else '../extra'] = '0'*64
                self.reseal(data)
                with self.subTest(key=key, action=action), self.assertRaisesRegex(ValueError, 'Git'):
                    self.check()

    def test_planned_stage_headers(self):
        # Synthetic RISC-V headers only. Source bytes and proof are from Git.
        def sha(path):
            raw = subprocess.check_output(['git', 'show', f'{PLAN_REV}:{path}'], cwd=board.ROOT)
            return hashlib.sha256(raw).hexdigest()

        overlay = set(self.data['overlay_sha256']) | {'app/gemm_node.h', 'app/gemm_wire.h', 'app/gemm_plan.h'}
        tools = set(self.data['tools_sha256']) | {'live_table.py'}
        data = dict(base=board.BASE, config='planned', features=board.switches('planned'),
                    overlay_head=PLAN_REV, overlay_changes=[], dump=[-1, -1],
                    overlay_sha256={p: sha('Platform/sw/' + p) for p in overlay},
                    tools_sha256={p: sha('tools/gemm/' + p) for p in tools},
                    plan_sha256=live_table.signature())
        self.args = ['planned', '0'*16, (-1, -1), 'riscv']
        for path, role, name in [(self.ref, 'reference', 'original'), (self.cand, 'candidate', 'planned')]:
            source = f'TRACE_SOURCE base={board.BASE}'
            if role == 'candidate':
                source += f' overlay_head={PLAN_REV} overlay_dirty=0'
            path.write_text(f'GEMM_BOARD {self.args[1]} {role} riscv {name} dump=-1,-1\n'
                            f'{source}\nTRACE_SWITCHES {board.switch_line(name)}\n')
        self.reseal(data)
        self.check()
        self.reseal(dict(data, plan_sha256='a'*64))
        with self.assertRaisesRegex(ValueError, 'plan SHA-256'):
            self.check()
        del data['tools_sha256']['live_table.py']
        self.reseal(data)
        with self.assertRaisesRegex(ValueError, 'Git'):
            self.check()


if __name__ == '__main__':
    unittest.main()
