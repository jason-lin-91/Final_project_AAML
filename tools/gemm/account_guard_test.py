#!/usr/bin/env python3
"""Reject plausible but wrong FFN1 dispatch and bound counters."""
import sys
import unittest

sys.dont_write_bytecode = True
from ffn1_account import K, M, N, check_bound, check_full_planners, check_path


class GuardTest(unittest.TestCase):
    def test_accelerated_path(self):
        for name, jobs in [('wide', 896), ('lanes', 512)]:
            row = dict(panel=1, resident_jobs=jobs, lane_jobs=jobs)
            check_path(row, name, False)
            fallback = dict(row, panel=0, lane_jobs=0)
            with self.assertRaises(ValueError):
                check_path(fallback, name, False)
            check_path(fallback, name, True)
        with self.assertRaises(ValueError):
            check_path(dict(panel=1, lane_jobs=123), 'fast64', False)

    def test_noop_planner(self):
        row = dict(config='wide', sample=0, commands=15, macs=1000)
        other = dict(row, config='wide_planner')
        check_full_planners([row, other])
        with self.assertRaises(ValueError):
            check_full_planners([row, dict(other, macs=1001)])

    def test_bound_work(self):
        # 0,1,2 exercise both high and low products in all four groups.
        data = bytes(i % 3 for i in range(M) for _ in range(K))
        dense = M*N*K
        row = dict(mode='min32', sample=0, op=46, certified_columns_by_group='0|0|0|0',
                   outputs=M*N, certified=0, group_certified=0, dense_macs=dense,
                   high_macs=dense, low_group_macs=dense, anchor_macs=4*K*N,
                   base_planes=8*dense, individual_planes=8*dense, group_planes=8*dense,
                   packed_group_planes=8*dense, range_planes=2*dense, range_split_group_planes=2*dense)
        check_bound(row, data)
        for field in ('high_macs','low_group_macs','anchor_macs','range_planes'):
            with self.assertRaisesRegex(ValueError, field):
                check_bound(dict(row, **{field:row[field]+1}), data)


if __name__ == '__main__':
    unittest.main()
