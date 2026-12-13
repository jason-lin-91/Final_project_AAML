#!/usr/bin/env bash
# Host mock only. No board commands. Run the timing phase serially.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-Platform/build/gemm-ffn1}
mkdir -p "$out/mock-unit" Platform/build
bash tools/gemm/run_mock_tests.sh "$out/mock-unit"
bash tools/gemm/run_driver_tests.sh 2>&1 | tee "$out/mock-unit/driver.log"
cases=pure,off,fast64,resident,lanes,wide4,wide,clamp,center,skip,stream,residual,mix,portable,chain
faults=fault_shift,fault_tail,fault_bias,fault_sync
python3 tools/gemm/pc_suite.py --out "$out/mock-pc" --configs "$faults,$cases" --parallel "${PARALLEL:-3}"
trace="Platform/build/gemm-suite/traces/$(cat "$out/mock-pc/trace_id.txt")/outputs.bin"
python3 tools/gemm/ffn1_audit.py --trace "$trace" --manifest "$out/mock-pc/reference.csv" --out "$out/zeros.csv"
python3 tools/gemm/ffn1_mode.py --trace "$trace" --manifest "$out/mock-pc/reference.csv" --out "$out/mode.csv"
"${CXX:-c++}" -std=c++11 -O3 -Itflite-micro -Itflite-micro/third_party/flatbuffers/include \
  tools/gemm/ffn1_bound.cc -o Platform/build/ffn1_bound
Platform/build/ffn1_bound "$trace" > "$out/bound.csv"
python3 tools/gemm/pc_suite.py --out "$out/mock-san" --cases 5 --sanitize --configs wide,stream,mix,portable,chain
python3 tools/gemm/ffn1_account.py "$out"
python3 tools/gemm/host_bench.py "$out" --ffn1
python3 tools/gemm/host_bench.py "$out" --confirm-ffn1
mkdir -p "$out/scalar"
python3 tools/gemm/board_smoke.py --config portable --scalar --out "$out/scalar" 2>&1 | tee "$out/scalar/build.log"
