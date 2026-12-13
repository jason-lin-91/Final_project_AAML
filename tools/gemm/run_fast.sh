#!/usr/bin/env bash
# Repeatable, isolated follow-up to run_pc_all. Run from a clean checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-Platform/build/gemm-fast}
mkdir -p "$out/mock-unit"
bash tools/gemm/run_mock_tests.sh "$out/mock-unit"
bash tools/gemm/run_driver_tests.sh 2>&1 | tee "$out/mock-unit/driver.log"
cases=pure,off,group32,group64,unique,constant,panel,rows32,reduce32,packed32,fast16,fast32,fast64,fast125,fastall
faults=fault_shift,fault_tail,fault_bias,fault_sync
python3 tools/gemm/pc_suite.py --out "$out/mock-pc" --configs "$faults,$cases" --parallel "${PARALLEL:-3}"
cat "$out/mock-pc/summary.csv"
trace="Platform/build/gemm-suite/traces/$(cat "$out/mock-pc/trace_id.txt")/outputs.bin"
python3 tools/gemm/repetition.py --trace "$trace" --manifest "$out/mock-pc/reference.csv" --out "$out/repetition.csv"
python3 tools/gemm/sparsity.py --trace "$trace" --manifest "$out/mock-pc/reference.csv" --out "$out/sparsity.csv"
python3 tools/gemm/pc_suite.py --out "$out/mock-san" --cases 5 --sanitize --configs constant,fast32,fast64,fastall
cat "$out/mock-san/summary.csv"
python3 tools/gemm/fast_account.py "$out"
python3 tools/gemm/host_bench.py "$out" --fast
